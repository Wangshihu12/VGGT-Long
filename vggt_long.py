import numpy as np
import argparse

import os
import glob
import threading
import torch
from tqdm.auto import tqdm
import cv2

import gc

try:
    import onnxruntime
except ImportError:
    print("onnxruntime not found. Sky segmentation may not work.")

from LoopModels.LoopModel import LoopDetector
from LoopModelDBoW.retrieval.retrieval_dbow import RetrievalDBOW
# from loop_utils.visual_util import segment_sky, download_file_from_url
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

import numpy as np

from loop_utils.sim3loop import Sim3LoopOptimizer
from loop_utils.sim3utils import *
from datetime import datetime

from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

from loop_utils.config_utils import load_config

def remove_duplicates(data_list):
    """
        data_list: [(67, (3386, 3406), 48, (2435, 2455)), ...]
    """
    seen = {} 
    result = []
    
    for item in data_list:
        if item[0] == item[2]:
            continue

        key = (item[0], item[2])
        
        if key not in seen.keys():
            seen[key] = True
            result.append(item)
    
    return result

class LongSeqResult:
    def __init__(self):
        self.combined_extrinsics = []
        self.combined_intrinsics = []
        self.combined_depth_maps = []
        self.combined_depth_confs = []
        self.combined_world_points = []
        self.combined_world_points_confs = []
        self.all_camera_poses = [] 

class VGGT_Long:
    def __init__(self, image_dir, save_dir, config):
        """
        初始化VGGT长序列处理器
        
        Args:
            image_dir (str): 输入图像目录路径
            save_dir (str): 结果保存目录路径  
            config (dict): 配置参数字典
        """
        # 保存配置参数
        self.config = config

        # 从配置中获取模型参数
        self.chunk_size = self.config['Model']['chunk_size']  # 块大小，控制每次处理的图像数量
        self.overlap = self.config['Model']['overlap']  # 重叠大小，相邻块之间的重叠帧数
        self.conf_threshold = 1.5  # 置信度阈值，用于过滤低质量匹配
        self.seed = 42  # 随机种子，保证结果可复现
        
        # 设备和数据类型配置
        self.device = "cuda" if torch.cuda.is_available() else "cpu"  # 自动选择GPU或CPU
        # 根据GPU计算能力选择合适的数据类型（Ampere架构及以上支持bfloat16）
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        
        # 功能开关
        self.sky_mask = False  # 天空分割掩码功能开关
        self.useDBoW = self.config['Model']['useDBoW']  # 是否使用DBoW词袋模型进行回环检测

        # 输入输出路径设置
        self.img_dir = image_dir  # 图像输入目录
        self.img_list = None  # 图像文件列表，稍后填充
        self.output_dir = save_dir  # 主输出目录

        # 创建各种结果存储目录
        self.result_unaligned_dir = os.path.join(save_dir, '_tmp_results_unaligned')  # 未对齐结果
        self.result_aligned_dir = os.path.join(save_dir, '_tmp_results_aligned')    # 对齐后结果  
        self.result_loop_dir = os.path.join(save_dir, '_tmp_results_loop')          # 回环检测结果
        self.pcd_dir = os.path.join(save_dir, 'pcd')                               # 点云数据目录
        
        # 确保所有目录存在
        os.makedirs(self.result_unaligned_dir, exist_ok=True)
        os.makedirs(self.result_aligned_dir, exist_ok=True)
        os.makedirs(self.result_loop_dir, exist_ok=True)
        os.makedirs(self.pcd_dir, exist_ok=True)
        
        # 初始化相机位姿列表
        self.all_camera_poses = []  # 存储所有帧的相机位姿

        # 临时文件清理配置
        self.delete_temp_files = self.config['Model']['delete_temp_files']

        print('加载模型...')

        # 创建并加载VGGT模型
        self.model = VGGT()
        # _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"  # 官方权重URL
        # model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))         # 在线下载方式
        
        # 从本地加载预训练权重
        _URL = self.config['Weights']['VGGT']  # 获取权重文件路径
        state_dict = torch.load(_URL, map_location='cuda')  # 加载权重到GPU内存
        self.model.load_state_dict(state_dict, strict=False)  # 加载权重，允许部分匹配

        # 设置模型为评估模式并移动到指定设备
        self.model.eval()  # 关闭dropout和batch normalization的训练模式
        self.model = self.model.to(self.device)  # 将模型移动到GPU/CPU

        # 天空分割模型会话（当前未启用）
        self.skyseg_session = None

        # 天空分割相关代码（已注释掉）
        # if self.sky_mask:
        #     print('Loading skyseg.onnx...')
        #     # Download skyseg.onnx if it doesn't exist
        #     if not os.path.exists("skyseg.onnx"):
        #         print("Downloading skyseg.onnx...")
        #         download_file_from_url("https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx", "skyseg.onnx")
        #     self.skyseg_session = onnxruntime.InferenceSession("skyseg.onnx")
        
        # 初始化数据结构用于存储处理结果
        self.chunk_indices = None  # 块索引列表，格式：[(begin_idx, end_idx), ...]
        self.loop_list = []        # 回环对列表，格式：[(frame_idx_1, frame_idx_2), ...]
        
        # 初始化回环优化器
        self.loop_optimizer = Sim3LoopOptimizer(self.config)

        # 相似变换参数存储
        self.sim3_list = []      # 相邻块间的Sim3变换，格式：[(s [1,], R [3,3], T [3,]), ...]
        self.loop_sim3_list = [] # 回环约束的Sim3变换，格式：[(chunk_idx_a, chunk_idx_b, s, R, T), ...]
        self.loop_predict_list = []  # 回环预测结果列表

        # 回环检测功能开关
        self.loop_enable = self.config['Model']['loop_enable']

        # 根据配置初始化回环检测模块
        if self.loop_enable:
            if self.useDBoW:
                # 使用DBoW词袋模型进行回环检测
                self.retrieval = RetrievalDBOW(config=self.config)
            else:
                # 使用深度学习模型进行回环检测
                loop_info_save_path = os.path.join(save_dir, "loop_closures.txt")
                self.loop_detector = LoopDetector(
                    image_dir=image_dir,
                    output=loop_info_save_path,
                    config=self.config
                )

        print('初始化完成.')

    def get_loop_pairs(self):
        """
        获取回环对：检测序列中存在回环闭合的图像帧对
        
        支持两种回环检测方法：
        1. DBoW2词袋模型方法
        2. DINO v2深度学习方法
        """
        
        if self.useDBoW:  # 使用DBoW2词袋模型进行回环检测
            # 遍历所有图像帧，逐帧进行回环检测
            for frame_id, img_path in tqdm(enumerate(self.img_list)):
                # 读取原始图像
                image_ori = np.array(Image.open(img_path))
                
                # 检查图像是否为灰度图，如果是则转换为RGB
                if len(image_ori.shape) == 2:
                    # 灰度图转RGB：复制灰度通道到三个颜色通道
                    image_ori = cv2.cvtColor(image_ori, cv2.COLOR_GRAY2RGB)

                frame = image_ori  # 当前帧图像 (height, width, 3)
                
                # 将图像缩放至原尺寸的0.5倍，减少计算量并提高检测速度
                # INTER_AREA插值适合缩小图像，能保持较好的图像质量
                frame = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                
                # 将当前帧添加到retrieval系统中，建立词袋模型特征描述
                self.retrieval(frame, frame_id)
                
                # 执行回环检测，返回候选的回环对
                # thresh: 相似度阈值，超过此值才认为是回环
                # num_repeat: 连续检测到的次数阈值，避免误检
                cands = self.retrieval.detect_loop(thresh=self.config['Loop']['DBoW']['thresh'], 
                                                num_repeat=self.config['Loop']['DBoW']['num_repeat'])

                # 如果检测到回环候选对
                if cands is not None:
                    (i, j) = cands  # 解包回环对，例如 cands = (812, 67) 表示第812帧和第67帧形成回环
                    
                    # 确认回环对的有效性，进行进一步验证
                    self.retrieval.confirm_loop(i, j)
                    
                    # 清空临时的回环候选列表，为下次检测做准备
                    self.retrieval.found.clear()
                    
                    # 将确认的回环对添加到主回环列表中
                    self.loop_list.append(cands)

                # 保存当前处理进度，将已处理的帧信息写入文件
                # 这样即使程序中断也能从之前的进度继续
                self.retrieval.save_up_to(frame_id)

        else:  # 使用DINO v2深度学习模型进行回环检测
            # 运行基于深度学习的回环检测器
            # 该方法会一次性处理所有图像，利用深度特征进行全局匹配
            self.loop_detector.run()
            
            # 从回环检测器中获取所有检测到的回环对列表
            self.loop_list = self.loop_detector.get_loop_list()

    def process_single_chunk(self, range_1, chunk_idx=None, range_2=None, is_loop=False):
        """
        处理单个图像块或回环对：使用VGGT模型对图像序列进行推理
        
        @param range_1: 第一个图像范围，格式为(start_idx, end_idx)
        @param chunk_idx: 块索引，用于标识当前处理的块（非回环模式下必需）
        @param range_2: 第二个图像范围，用于回环检测时的第二个图像序列
        @param is_loop: 是否为回环处理模式，影响结果保存路径和处理逻辑
        @return: 回环模式或双范围模式下返回预测结果，否则返回None（节省内存）
        """
        # 解包第一个图像范围的起始和结束索引
        start_idx, end_idx = range_1
        # 获取第一个范围内的图像路径列表
        chunk_image_paths = self.img_list[start_idx:end_idx]
        
        # 如果提供了第二个范围（用于回环检测）
        if range_2 is not None:
            start_idx, end_idx = range_2
            # 将第二个范围的图像路径添加到列表中
            chunk_image_paths += self.img_list[start_idx:end_idx]

        # 加载并预处理图像，转换为模型输入格式并移动到GPU
        images = load_and_preprocess_images(chunk_image_paths).to(self.device)
        print(f"Loaded {len(images)} images")
        
        # 验证图像张量的维度格式：[批次大小, 通道数, 高度, 宽度]
        assert len(images.shape) == 4  # 确保是4维张量
        assert images.shape[1] == 3    # 确保是3通道RGB图像

        # 清理GPU缓存，释放不必要的内存
        torch.cuda.empty_cache()
        
        # 模型推理阶段：禁用梯度计算以节省内存和提高速度
        with torch.no_grad():
            # 使用自动混合精度加速推理，减少显存占用
            with torch.cuda.amp.autocast(dtype=self.dtype):
                predictions = self.model(images)  # 使用VGGT模型进行前向推理
        
        # 推理完成后再次清理GPU缓存
        torch.cuda.empty_cache()

        print("将模型输出的位姿编码转换为相机外参矩阵和内参矩阵...")
        # 将模型输出的位姿编码转换为相机外参矩阵和内参矩阵
        # pose_enc: 模型输出的位姿编码  images.shape[-2:]: 图像的高度和宽度
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
        
        # 将转换后的矩阵添加到预测结果中
        predictions["extrinsic"] = extrinsic  # 相机外参矩阵（位置和姿态）
        predictions["intrinsic"] = intrinsic  # 相机内参矩阵（焦距、主点等）
        
        print("处理模型输出...")
        # 将所有预测结果从GPU张量转换为CPU上的numpy数组
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                # 移动到CPU，转换为numpy格式，并去除批次维度
                predictions[key] = predictions[key].cpu().numpy().squeeze(0)
        
        # 根据处理类型确定保存路径和文件名
        if is_loop:
            # 回环处理：保存到回环结果目录
            save_dir = self.result_loop_dir
            # 文件名包含两个图像范围的索引信息
            filename = f"loop_{range_1[0]}_{range_1[1]}_{range_2[0]}_{range_2[1]}.npy"
        else:
            # 常规块处理：保存到未对齐结果目录
            if chunk_idx is None:
                raise ValueError("chunk_idx 必须提供，当 is_loop 为 False 时")
            save_dir = self.result_unaligned_dir
            filename = f"chunk_{chunk_idx}.npy"
        
        # 构建完整的保存路径
        save_path = os.path.join(save_dir, filename)
                    
        # 对于非回环的单范围处理，保存相机位姿信息到全局列表
        if not is_loop and range_2 is None:
            extrinsics = predictions['extrinsic']  # 获取外参矩阵
            chunk_range = self.chunk_indices[chunk_idx]  # 获取块的图像范围
            # 将块范围和对应的相机位姿作为元组添加到全局位姿列表
            self.all_camera_poses.append((chunk_range, extrinsics))

        # 处理深度图：去除多余的维度
        predictions['depth'] = np.squeeze(predictions['depth'])

        # 将预测结果保存为.npy文件到磁盘，释放内存
        np.save(save_path, predictions)
        
        # 返回策略：回环处理或双范围处理时返回结果，常规处理返回None节省内存
        return predictions if is_loop or range_2 is not None else None
    
    def process_long_sequence(self):
        """
        处理长序列图像：VGGT长序列SLAM的主处理函数
        
        主要流程包括：
        1. 图像序列分块处理
        2. 回环检测和处理（可选）
        3. 相邻块间对齐
        4. 回环约束优化（可选）
        5. 全局对齐和点云生成
        """
        
        # 验证配置参数的合理性
        if self.overlap >= self.chunk_size:
            raise ValueError(f"[SETTING ERROR] Overlap ({self.overlap}) must be less than chunk size ({self.chunk_size})")
        
        # 根据图像数量和块大小计算分块策略
        if len(self.img_list) <= self.chunk_size:
            # 图像数量小于等于块大小，只需要一个块
            num_chunks = 1
            self.chunk_indices = [(0, len(self.img_list))]
        else:
            # 图像数量超过块大小，需要分多个块处理
            step = self.chunk_size - self.overlap  # 计算步长（考虑重叠）
            num_chunks = (len(self.img_list) - self.overlap + step - 1) // step  # 向上取整计算块数
            self.chunk_indices = []
            
            # 为每个块计算起始和结束索引
            for i in range(num_chunks):
                start_idx = i * step  # 当前块的起始索引
                end_idx = min(start_idx + self.chunk_size, len(self.img_list))  # 当前块的结束索引（不超过总图像数）
                self.chunk_indices.append((start_idx, end_idx))
        
        # 如果启用回环检测功能
        if self.loop_enable:
            print('回环 SIM(3) 估计...')
            # 处理回环对，将帧级回环转换为块级回环
            loop_results = process_loop_list(self.chunk_indices, 
                                            self.loop_list, 
                                            half_window = int(self.config['Model']['loop_chunk_size'] / 2))
            # 去除重复的回环对
            loop_results = remove_duplicates(loop_results)
            print(loop_results)
            
            # 处理每个回环对，格式例如：(31, (1574, 1594), 2, (129, 149))
            # 表示：块31的帧范围(1574,1594)与块2的帧范围(129,149)形成回环
            for item in loop_results:
                # 处理回环对应的图像块，获取预测结果
                single_chunk_predictions = self.process_single_chunk(item[1], range_2=item[3], is_loop=True)
                
                # 保存回环预测结果，包含块索引信息和预测数据
                self.loop_predict_list.append((item, single_chunk_predictions))
                print(item)

        print(f"Processing {len(self.img_list)} images in {num_chunks} chunks of size {self.chunk_size} with {self.overlap} overlap")

        # 逐个处理所有图像块
        for chunk_idx in range(len(self.chunk_indices)):
            print(f'[Progress]: {chunk_idx}/{len(self.chunk_indices)}')
            # 处理单个块，结果保存到磁盘以节省内存
            self.process_single_chunk(self.chunk_indices[chunk_idx], chunk_idx=chunk_idx)
            torch.cuda.empty_cache()  # 清理GPU缓存

        # 释放模型内存，为后续对齐操作腾出空间
        del self.model  # 保存GPU内存
        torch.cuda.empty_cache()

        print("对齐所有块...")
        # 对齐相邻的图像块
        for chunk_idx in range(len(self.chunk_indices)-1):
            
            print(f"Aligning {chunk_idx} and {chunk_idx+1} (Total {len(self.chunk_indices)-1})")
            # 加载相邻两个块的预测数据
            chunk_data1 = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx}.npy"), allow_pickle=True).item()
            chunk_data2 = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx+1}.npy"), allow_pickle=True).item()
            
            # 提取重叠区域的3D点云和置信度
            point_map1 = chunk_data1['world_points'][-self.overlap:]  # 第一个块的最后overlap帧
            point_map2 = chunk_data2['world_points'][:self.overlap]   # 第二个块的前overlap帧
            conf1 = chunk_data1['world_points_conf'][-self.overlap:]  # 对应的置信度
            conf2 = chunk_data2['world_points_conf'][:self.overlap]

            # 计算动态置信度阈值，基于两个块的置信度中位数
            conf_threshold = min(np.median(conf1), np.median(conf2)) * 0.1
            
            # 使用加权点云对齐算法估计Sim3变换参数
            s, R, t = weighted_align_point_maps(point_map1, 
                                                conf1, 
                                                point_map2, 
                                                conf2, 
                                                conf_threshold=conf_threshold,
                                                config=self.config)
            print("估计尺度:", s)      # 尺度因子
            print("估计旋转:\n", R) # 旋转矩阵
            print("估计平移:", t) # 平移向量

            # 保存相邻块间的Sim3变换参数
            self.sim3_list.append((s, R, t))

        # 处理回环约束（如果启用）
        if self.loop_enable:
            for item in self.loop_predict_list:
                # 解析回环信息
                chunk_idx_a = item[0][0]  # 第一个块的索引
                chunk_idx_b = item[0][2]  # 第二个块的索引
                chunk_a_range = item[0][1]  # 第一个块的帧范围
                chunk_b_range = item[0][3]  # 第二个块的帧范围

                print('chunk_a 对齐')
                # 处理第一个块的回环约束
                # 提取回环预测结果中对应第一个块范围的点云数据
                point_map_loop = item[1]['world_points'][:chunk_a_range[1] - chunk_a_range[0]]
                conf_loop = item[1]['world_points_conf'][:chunk_a_range[1] - chunk_a_range[0]]
                
                # 计算相对于块起始位置的索引偏移
                chunk_a_rela_begin = chunk_a_range[0] - self.chunk_indices[chunk_idx_a][0]
                chunk_a_rela_end = chunk_a_rela_begin + chunk_a_range[1] - chunk_a_range[0]
                
                print(self.chunk_indices[chunk_idx_a])
                print(chunk_a_range)
                print(chunk_a_rela_begin, chunk_a_rela_end)
                
                # 加载对应块的数据
                chunk_data_a = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx_a}.npy"), allow_pickle=True).item()
                
                # 提取对应范围的点云和置信度
                point_map_a = chunk_data_a['world_points'][chunk_a_rela_begin:chunk_a_rela_end]
                conf_a = chunk_data_a['world_points_conf'][chunk_a_rela_begin:chunk_a_rela_end]
            
                # 计算置信度阈值并进行点云对齐
                conf_threshold = min(np.median(conf_a), np.median(conf_loop)) * 0.1
                s_a, R_a, t_a = weighted_align_point_maps(point_map_a, 
                                                        conf_a, 
                                                        point_map_loop, 
                                                        conf_loop, 
                                                        conf_threshold=conf_threshold,
                                                        config=self.config)
                print("估计尺度:", s_a)
                print("估计旋转:\n", R_a)
                print("估计平移:", t_a)

                print('chunk_b 对齐')
                # 处理第二个块的回环约束（类似第一个块的处理）
                point_map_loop = item[1]['world_points'][-chunk_b_range[1] + chunk_b_range[0]:]
                conf_loop = item[1]['world_points_conf'][-chunk_b_range[1] + chunk_b_range[0]:]
                
                chunk_b_rela_begin = chunk_b_range[0] - self.chunk_indices[chunk_idx_b][0]
                chunk_b_rela_end = chunk_b_rela_begin + chunk_b_range[1] - chunk_b_range[0]
                
                print(self.chunk_indices[chunk_idx_b])
                print(chunk_b_range)
                print(chunk_b_rela_begin, chunk_b_rela_end)
                
                chunk_data_b = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx_b}.npy"), allow_pickle=True).item()
                
                point_map_b = chunk_data_b['world_points'][chunk_b_rela_begin:chunk_b_rela_end]
                conf_b = chunk_data_b['world_points_conf'][chunk_b_rela_begin:chunk_b_rela_end]
            
                conf_threshold = min(np.median(conf_b), np.median(conf_loop)) * 0.1
                s_b, R_b, t_b = weighted_align_point_maps(point_map_b, 
                                                        conf_b, 
                                                        point_map_loop, 
                                                        conf_loop, 
                                                        conf_threshold=conf_threshold,
                                                        config=self.config)
                print("估计尺度:", s_b)
                print("估计旋转:\n", R_b)
                print("估计平移:", t_b)

                print('a -> b SIM 3')
                # 计算从块A到块B的复合Sim3变换
                s_ab, R_ab, t_ab = compute_sim3_ab((s_a, R_a, t_a), (s_b, R_b, t_b))
                print("估计尺度:", s_ab)
                print("估计旋转:\n", R_ab)
                print("估计平移:", t_ab)

                # 保存回环约束的Sim3变换
                self.loop_sim3_list.append((chunk_idx_a, chunk_idx_b, (s_ab, R_ab, t_ab)))

        # 如果启用回环，进行全局优化
        if self.loop_enable:
            # 将相对变换转换为绝对位姿
            input_abs_poses = self.loop_optimizer.sequential_to_absolute_poses(self.sim3_list)
            
            # 使用回环约束优化Sim3变换序列
            self.sim3_list = self.loop_optimizer.optimize(self.sim3_list, self.loop_sim3_list)
            
            # 获取优化后的绝对位姿
            optimized_abs_poses = self.loop_optimizer.sequential_to_absolute_poses(self.sim3_list)

            # 提取位姿的x, z坐标用于可视化
            def extract_xyz(pose_tensor):
                """提取位姿张量的x, y, z坐标"""
                poses = pose_tensor.cpu().numpy()
                return poses[:, 0], poses[:, 1], poses[:, 2]
            
            x0, _, y0 = extract_xyz(input_abs_poses)      # 优化前的轨迹
            x1, _, y1 = extract_xyz(optimized_abs_poses)  # 优化后的轨迹

            # 生成优化效果可视化图
            plt.figure(figsize=(8, 6))
            plt.plot(x0, y0, 'o--', alpha=0.45, label='Before Optimization')  # 优化前轨迹
            plt.plot(x1, y1, 'o-', label='After Optimization')               # 优化后轨迹
            
            # 绘制回环约束
            for i, j, _ in self.loop_sim3_list:
                plt.plot([x0[i], x0[j]], [y0[i], y0[j]], 'r--', alpha=0.25, label='Loop (Before)' if i == 5 else "")
                plt.plot([x1[i], x1[j]], [y1[i], y1[j]], 'g-', alpha=0.35, label='Loop (After)' if i == 5 else "")
            
            plt.gca().set_aspect('equal')
            plt.title("Sim3 Loop Closure Optimization")
            plt.xlabel("x")
            plt.ylabel("z")
            plt.legend()
            plt.grid(True)
            plt.axis("equal")
            
            # 保存优化结果图
            save_path = os.path.join(self.output_dir, 'sim3_opt_result.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

        print('应用对齐')
        # 累积Sim3变换，从相对变换转换为累积变换
        self.sim3_list = accumulate_sim3_transforms(self.sim3_list)
        
        # 应用累积变换对所有块进行全局对齐
        for chunk_idx in range(len(self.chunk_indices)-1):
            print(f'Applying {chunk_idx+1} -> {chunk_idx} (Total {len(self.chunk_indices)-1})')
            s, R, t = self.sim3_list[chunk_idx]  # 获取累积的Sim3变换参数
            
            # 加载待对齐的块数据
            chunk_data = np.load(os.path.join(self.result_unaligned_dir, f"chunk_{chunk_idx+1}.npy"), allow_pickle=True).item()
            
            # 应用Sim3变换到3D点云
            chunk_data['world_points'] = apply_sim3_direct(chunk_data['world_points'], s, R, t)
            
            # 保存对齐后的块数据
            aligned_path = os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx+1}.npy")
            np.save(aligned_path, chunk_data)
            
            # 特殊处理第一个块（作为全局坐标系的参考）
            if chunk_idx == 0:
                chunk_data_first = np.load(os.path.join(self.result_unaligned_dir, f"chunk_0.npy"), allow_pickle=True).item()
                np.save(os.path.join(self.result_aligned_dir, "chunk_0.npy"), chunk_data_first)
            
            # 加载已对齐的块数据用于点云生成
            aligned_chunk_data = np.load(os.path.join(self.result_aligned_dir, f"chunk_{chunk_idx}.npy"), allow_pickle=True).item() if chunk_idx > 0 else chunk_data_first
            
            # 准备点云数据：3D点、颜色、置信度
            points = aligned_chunk_data['world_points'].reshape(-1, 3)  # 重塑为N×3的点云
            colors = (aligned_chunk_data['images'].transpose(0, 2, 3, 1).reshape(-1, 3) * 255).astype(np.uint8)  # RGB颜色
            confs = aligned_chunk_data['world_points_conf'].reshape(-1)  # 置信度
            
            # 保存高置信度的点云到PLY文件
            ply_path = os.path.join(self.pcd_dir, f'{chunk_idx}_pcd.ply')
            save_confident_pointcloud_batch(
                points=points,              # 3D点坐标
                colors=colors,              # RGB颜色
                confs=confs,                # 置信度
                output_path=ply_path,
                # 动态置信度阈值，基于平均置信度和配置系数
                conf_threshold=np.mean(confs) * self.config['Model']['Pointcloud_Save']['conf_threshold_coef'],
                sample_ratio=self.config['Model']['Pointcloud_Save']['sample_ratio']  # 采样比例
            )

        # 保存所有相机位姿到文件
        self.save_camera_poses()
        
        print('Done.')

    
    def run(self):
        """
        运行VGGT长序列SLAM处理的主函数
        
        主要流程：
        1. 加载图像文件列表
        2. 执行回环检测（如果启用）
        3. 释放回环检测相关内存
        4. 执行长序列处理
        """
        
        print(f"加载图像 from {self.img_dir}...")
        
        # 搜索指定目录下的所有JPG和PNG格式图像文件
        # 使用glob模块进行文件匹配，支持常见的图像格式
        self.img_list = sorted(glob.glob(os.path.join(self.img_dir, "*.jpg")) + 
                                glob.glob(os.path.join(self.img_dir, "*.png")))
        
        # print(self.img_list)  # 调试用：打印图像文件列表
        
        # 验证是否找到图像文件，如果目录为空则抛出异常
        if len(self.img_list) == 0:
            raise ValueError(f"[DIR EMPTY] No images found in {self.img_dir}!")
        
        print(f"找到 {len(self.img_list)} 张图像")

        # 如果启用了回环检测功能
        if self.loop_enable:
            # 执行回环对检测，识别序列中的回环闭合
            self.get_loop_pairs()

            # 根据使用的回环检测方法释放相应的内存
            if self.useDBoW:
                # 使用DBoW2方法：关闭retrieval系统释放CPU内存
                self.retrieval.close()  # 保存CPU内存
                gc.collect()  # 强制执行垃圾回收，清理未引用的对象
            else:
                # 使用DINO v2方法：删除loop_detector释放GPU内存  
                del self.loop_detector  # 保存GPU内存
        
        # 清理GPU缓存，为后续的长序列处理腾出显存空间
        torch.cuda.empty_cache()

        # 执行核心的长序列处理流程
        # 包括：分块处理、相邻块对齐、回环优化、点云生成等
        self.process_long_sequence()

    def save_camera_poses(self):
        """
        保存所有块的相机位姿到txt和ply文件
        
        功能说明：
        - txt文件：每行包含一个4x4的C2W（相机到世界）矩阵，展开为16个数值
        - ply文件：将相机位姿可视化为3D点，不同块使用不同颜色
        """
        
        # 为不同的块定义颜色列表，用于ply文件的可视化
        # 每个块使用不同颜色，便于在3D查看器中区分
        chunk_colors = [
            [255, 0, 0],    # 红色
            [0, 255, 0],    # 绿色
            [0, 0, 255],    # 蓝色
            [255, 255, 0],  # 黄色
            [255, 0, 255],  # 洋红色
            [0, 255, 255],  # 青色
            [128, 0, 0],    # 深红色
            [0, 128, 0],    # 深绿色
            [0, 0, 128],    # 深蓝色
            [128, 128, 0],  # 橄榄色
        ]
        
        print("保存所有相机位姿到txt文件...")
        
        # 初始化所有位姿的数组，长度等于图像总数
        all_poses = [None] * len(self.img_list)
        
        # 处理第一个块的相机位姿（作为全局坐标系的参考）
        first_chunk_range, first_chunk_extrinsics = self.all_camera_poses[0]
        
        # 遍历第一个块中的每一帧
        for i, idx in enumerate(range(first_chunk_range[0], first_chunk_range[1])):
            # 构建4x4的世界到相机变换矩阵（W2C）
            w2c = np.eye(4)  # 初始化为单位矩阵
            w2c[:3, :] = first_chunk_extrinsics[i]  # 前3行为[R|t]，第4行保持[0,0,0,1]
            
            # 计算相机到世界变换矩阵（C2W），即W2C的逆矩阵
            c2w = np.linalg.inv(w2c)
            
            # 将C2W矩阵存储到对应的图像索引位置
            all_poses[idx] = c2w

        # 处理其他块的相机位姿（需要应用Sim3变换对齐到第一个块）
        for chunk_idx in range(1, len(self.all_camera_poses)):
            chunk_range, chunk_extrinsics = self.all_camera_poses[chunk_idx]
            
            # 获取当前块相对于第一个块的Sim3变换参数
            # 注意：调用save_camera_poses()时，所有sim3变换已经累积对齐到第一个块
            s, R, t = self.sim3_list[chunk_idx-1]
            
            # 构建4x4的Sim3变换矩阵
            S = np.eye(4)        # 初始化单位矩阵
            S[:3, :3] = s * R    # 左上3x3块为缩放旋转矩阵sR
            S[:3, 3] = t         # 右上3x1块为平移向量t
            # 第4行保持[0,0,0,1]不变

            # 遍历当前块中的每一帧
            for i, idx in enumerate(range(chunk_range[0], chunk_range[1])):
                # 构建当前帧的世界到相机变换矩阵
                w2c = np.eye(4)
                w2c[:3, :] = chunk_extrinsics[i]
                
                # 计算相机到世界变换矩阵
                c2w = np.linalg.inv(w2c)

                # 应用Sim3变换将当前块的位姿对齐到全局坐标系
                # 注意：使用左乘，因为变换顺序是先局部C2W再全局变换S
                transformed_c2w = S @ c2w
                
                # 存储变换后的位姿
                all_poses[idx] = transformed_c2w

        # 保存相机位姿到txt文件
        poses_path = os.path.join(self.output_dir, 'camera_poses.txt')
        with open(poses_path, 'w') as f:
            for pose in all_poses:
                # 将4x4矩阵展开为一维数组（16个元素）
                flat_pose = pose.flatten()
                # 每行写入16个浮点数，用空格分隔
                f.write(' '.join([str(x) for x in flat_pose]) + '\n')
        
        print(f"相机位姿保存到 {poses_path}")
        
        # 保存相机位姿的3D可视化文件（PLY格式）
        ply_path = os.path.join(self.output_dir, 'camera_poses.ply')
        with open(ply_path, 'w') as f:
            # 写入PLY文件头部信息
            f.write('ply\n')
            f.write('format ascii 1.0\n')                    # ASCII格式
            f.write(f'element vertex {len(all_poses)}\n')     # 顶点数量
            f.write('property float x\n')                     # x坐标属性
            f.write('property float y\n')                     # y坐标属性  
            f.write('property float z\n')                     # z坐标属性
            f.write('property uchar red\n')                   # 红色分量
            f.write('property uchar green\n')                 # 绿色分量
            f.write('property uchar blue\n')                  # 蓝色分量
            f.write('end_header\n')                           # 头部结束标志
            
            # 使用第一个颜色（红色）作为所有相机位置的颜色
            # TODO: 可以根据块索引使用不同颜色来区分不同块的相机位置
            color = chunk_colors[0]
            
            # 写入每个相机位置的坐标和颜色信息
            for pose in all_poses:
                # 提取相机位置（C2W矩阵的平移部分）
                position = pose[:3, 3]
                # 写入位置坐标和颜色值
                f.write(f'{position[0]} {position[1]} {position[2]} {color[0]} {color[1]} {color[2]}\n')
        
        print(f"相机位姿可视化保存到 {ply_path}")

    
    def close(self):
        """
        清理临时文件并计算回收的磁盘空间
        
        该方法删除处理过程中在三个目录下生成的所有临时文件：
        - 未对齐结果目录
        - 已对齐结果目录  
        - 回环结果目录
        
        磁盘空间回收示例：
        - KITTI 00序列（4500帧）：约50 GiB
        - KITTI 05序列（2700帧）：约35 GiB
        - 短序列（300帧）：约5 GiB
        """
        
        # 检查配置是否允许删除临时文件
        if not self.delete_temp_files:
            # 如果配置禁用临时文件删除，直接返回
            return
        
        # 初始化累计释放空间的计数器
        total_space = 0

        print(f'Deleting the temp files under {self.result_unaligned_dir}')
        # 清理未对齐结果目录下的所有文件
        for filename in os.listdir(self.result_unaligned_dir):
            # 构建完整的文件路径
            file_path = os.path.join(self.result_unaligned_dir, filename)
            
            # 确认是文件而非目录
            if os.path.isfile(file_path):
                # 累计文件大小到总释放空间中
                total_space += os.path.getsize(file_path)
                # 删除文件
                os.remove(file_path)

        print(f'Deleting the temp files under {self.result_aligned_dir}')
        # 清理已对齐结果目录下的所有文件
        for filename in os.listdir(self.result_aligned_dir):
            # 构建完整的文件路径
            file_path = os.path.join(self.result_aligned_dir, filename)
            
            # 确认是文件而非目录
            if os.path.isfile(file_path):
                # 累计文件大小到总释放空间中
                total_space += os.path.getsize(file_path)
                # 删除文件
                os.remove(file_path)

        print(f'Deleting the temp files under {self.result_loop_dir}')
        # 清理回环结果目录下的所有文件
        for filename in os.listdir(self.result_loop_dir):
            # 构建完整的文件路径
            file_path = os.path.join(self.result_loop_dir, filename)
            
            # 确认是文件而非目录
            if os.path.isfile(file_path):
                # 累计文件大小到总释放空间中
                total_space += os.path.getsize(file_path)
                # 删除文件
                os.remove(file_path)
        
        print('Deleting temp files done.')

        # 将字节转换为GiB（1 GiB = 1024³ 字节）并显示回收的磁盘空间
        print(f"Saved disk space: {total_space/1024/1024/1024:.4f} GiB")


if __name__ == '__main__':
    """
    VGGT-Long主程序入口点
    
    完整的处理流程：
    1. 解析命令行参数
    2. 加载配置文件
    3. 创建实验保存目录
    4. 执行VGGT长序列处理
    5. 清理临时文件并合并点云
    """

    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='VGGT-Long')
    
    # 添加必需的图像目录参数
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Image path')  # 输入图像目录路径
    
    # 添加可选的配置文件参数，默认使用基础配置
    parser.add_argument('--config', type=str, required=False, default='./configs/base_config.yaml',
                        help='Config file path')  # 配置文件路径
    
    # 解析命令行参数
    args = parser.parse_args()

    # 加载YAML配置文件
    config = load_config(args.config)

    # 获取输入图像目录路径
    image_dir = args.image_dir
    path = image_dir.split("/")  # 分割路径用于创建目录名（当前未使用）
    
    # 生成当前时间戳，用于创建唯一的实验目录
    current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    
    # 设置实验结果的根目录
    exp_dir = './exps'

    # 创建实验保存目录
    # 目录名格式：./exps/图像路径_替换斜杠为下划线/时间戳
    save_dir = os.path.join(
            exp_dir, image_dir.replace("/", "_"), current_datetime
        )
    
    # 备用的目录命名方案（已注释）
    # save_dir = os.path.join(
    #     exp_dir, path[-3] + "_" + path[-2] + "_" + path[-1], current_datetime
    # )

    # 确保保存目录存在，如不存在则创建
    if not os.path.exists(save_dir): 
        os.makedirs(save_dir)
        print(f'The exp will be saved under dir: {save_dir}')

    # 如果配置指定使用numba加速的对齐方法，预热numba编译器
    # numba首次运行时需要编译，预热可以避免后续处理时的延迟
    if config['Model']['align_method'] == 'numba':
        warmup_numba()

    # 创建VGGT长序列处理实例
    vggt_long = VGGT_Long(image_dir, save_dir, config)
    
    # 执行完整的VGGT长序列SLAM处理流程
    vggt_long.run()
    
    # 清理临时文件，释放磁盘空间
    vggt_long.close()

    # 显式删除处理实例，释放内存资源
    del vggt_long
    
    # 清理GPU缓存
    torch.cuda.empty_cache()
    
    # 强制执行Python垃圾回收，确保内存完全释放
    gc.collect()

    # 设置合并后点云文件的保存路径
    all_ply_path = os.path.join(save_dir, f'pcd/combined_pcd.ply')
    
    # 指定包含各个块点云文件的输入目录
    input_dir = os.path.join(save_dir, f'pcd')
    
    print("Saving all the point clouds")
    
    # 将所有块的点云文件合并为一个完整的点云文件
    # 这样便于后续的3D可视化和分析
    merge_ply_files(input_dir, all_ply_path)
    
    print('VGGT Long done.')
    
    # 正常退出程序
    sys.exit()