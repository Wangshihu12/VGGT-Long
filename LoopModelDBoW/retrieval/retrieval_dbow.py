import os
import time
from multiprocessing import Process, Queue, Value
import numpy as np
from einops import parse_shape

try:
    import dpretrieval
    dpretrieval.DPRetrieval
except:
    print("Couldn't load dpretrieval. It may not be installed.")
from collections import OrderedDict

# from logging_utils import Log

def _dbow_loop(in_queue, out_queue, vocab_path, ready):
    """
    DBoW检索循环处理函数，在独立进程中运行
    
    功能描述：
    - 初始化DBoW检索器
    - 循环处理输入队列中的图像数据
    - 将图像插入到检索数据库中
    - 执行检索查询并返回相似图像
    - 将查询结果发送到输出队列
    
    参数说明：
    - in_queue：输入队列，接收 (帧序号, 图像数据) 元组
    - out_queue：输出队列，发送 (帧序号, 查询结果) 元组  
    - vocab_path：ORB词典文件路径，用于特征描述符量化
    - ready：共享变量，用于标记进程初始化完成状态
    """
    # 初始化DBoW检索器，使用指定词典和50个候选返回数量
    dbow = dpretrieval.DPRetrieval(vocab_path, 50)
    
    # 标记进程已准备就绪，通知主进程可以开始发送数据
    ready.value = 1
    
    # 主循环：持续处理图像检索任务
    while True:
        # 从输入队列获取图像数据：n为帧序号，image为图像数组
        n, image = in_queue.get()
        
        # 将图像插入到DBoW检索数据库中，用于后续检索
        dbow.insert_image(image)
        
        # 查询与当前帧最相似的历史帧，返回相似度分数和匹配帧信息
        q = dbow.query(n)
        
        # 将查询结果放入输出队列：(帧序号, 查询结果)
        out_queue.put((n, q))

class RetrievalDBOW:
    """
    基于DBoW（词袋模型）的图像检索和回环检测类
    
    功能描述：
    - 使用ORB特征和词袋模型进行图像相似性检索
    - 在独立进程中运行DBoW检索以提高性能
    - 管理图像缓冲区和检索结果
    - 检测SLAM系统中的回环闭合
    - 避免冗余的回环边缘检测
    """

    def __init__(self, config):
        """
        初始化DBoW检索系统
        
        @param config: 配置字典，包含词典路径和NMS参数
        """
        self.config = config
        # 获取ORB词典文件路径，用于特征描述符量化
        vocab_path = self.config['Weights']['DBoW']
        # 获取非极大值抑制（NMS）距离阈值，用于过滤冗余回环
        self.NMS = self.config['Loop']['DBoW']['NMS']
        
        # 检查词典文件是否存在，如不存在则抛出异常并提供下载链接
        if not os.path.exists(vocab_path):
            raise FileNotFoundError("""Missing the ORB vocabulary. Please download and un-tar it from """
                                  """https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/master/Vocabulary/ORBvoc.txt.tar.gz""")

        # 图像缓冲区：存储待处理的图像，键为帧序号，值为图像数据
        self.image_buffer = {}
        # 存储状态数组：标记哪些帧已经被保存到检索数据库中
        self.stored_indices = np.zeros(100000, dtype=bool)

        # 回环闭合跟踪：记录已检测和已确认的回环
        self.prev_loop_closes = []  # 已确认的回环闭合列表，存储(i,j)帧对
        self.found = []  # 检测到的候选回环匹配列表

        # 在独立进程中运行DBoW检索，避免阻塞主线程
        self.in_queue = Queue(maxsize=20)   # 输入队列：发送图像到DBoW进程
        self.out_queue = Queue(maxsize=20)  # 输出队列：接收DBoW检索结果
        ready = Value('i', 0)  # 共享变量：标记DBoW进程是否准备就绪
        
        # 启动DBoW检索进程
        self.proc = Process(target=_dbow_loop, args=(self.in_queue, self.out_queue, vocab_path, ready))
        self.proc.start()
        
        # 正在处理的图像计数器
        self.being_processed = 0
        
        # 等待DBoW进程初始化完成
        while not ready.value:
            time.sleep(0.01)

    def keyframe(self, k):
        """
        关键帧处理：重新整理图像缓冲区
        
        功能描述：
        当某一帧被标记为关键帧时，安全地缓存该帧之前（包括该帧）的所有图像
        
        @param k: 关键帧的序号
        """
        # 创建当前图像缓冲区的副本
        tmp = dict(self.image_buffer)
        # 清空原缓冲区
        self.image_buffer.clear()
        
        # 重新组织缓冲区：调整帧序号以k为基准
        for n, v in tmp.items():
            if n != k:
                # 如果帧序号大于关键帧，则减1；否则保持不变
                key = (n-1) if (n > k) else n
                self.image_buffer[key] = v

    def save_up_to(self, c):
        """
        将指定帧之前的所有图像添加到检索数据库
        
        功能描述：
        遍历图像缓冲区，将序号小于等于c的帧发送到DBoW进程进行处理
        
        @param c: 截止帧序号，该帧及之前的所有帧将被保存
        """
        # 遍历图像缓冲区中的所有帧
        for n in list(self.image_buffer):
            if n <= c:  # 如果帧序号小于等于截止序号
                # 确保该帧尚未被存储
                assert not self.stored_indices[n]
                
                # 从缓冲区取出图像数据
                img = self.image_buffer.pop(n)
                
                # 将图像发送到DBoW检索进程
                self.in_queue.put((n, img))
                
                # 标记该帧已被存储
                self.stored_indices[n] = True
                
                # 增加正在处理的图像计数
                self.being_processed += 1

    def confirm_loop(self, i, j):
        """
        确认回环闭合，记录已确认的回环边缘
        
        功能描述：
        将确认的回环闭合添加到记录中，用于后续的冗余检测
        
        @param i: 当前帧序号（较大值）
        @param j: 匹配的历史帧序号（较小值）
        """
        # 确保当前帧序号大于历史帧序号
        assert i > j
        # 将回环闭合添加到已确认列表中
        self.prev_loop_closes.append((i, j))

    def _repetition_check(self, idx, num_repeat):
        """
        检查是否检索到了指定数量的连续帧
        
        功能描述：
        验证最近检测到的匹配是否满足连续性要求，用于提高回环检测的可靠性
        
        @param idx: 当前帧索引
        @param num_repeat: 需要的连续匹配帧数量
        @return: 如果满足条件返回(i, j)帧对，否则返回None
        """
        # 如果检测到的匹配数量不足，直接返回
        if (len(self.found) < num_repeat):
            return
            
        # 获取最近的num_repeat个匹配结果
        latest = self.found[-num_repeat:]
        # 解析第一个和最后一个匹配的帧信息
        (b, _), (i, j), _ = latest
        
        # 检查是否为连续的num_repeat帧
        if (1 + idx - b) == num_repeat:
            # 返回匹配帧对，max(j,1)避免三元组以0为中心
            return (i, max(j,1))

    def detect_loop(self, thresh, num_repeat=1):
        """
        检测回环闭合的主要接口
        
        功能描述：
        持续从输出队列中获取检索结果，直到队列为空或找到有效的回环匹配
        
        @param thresh: 相似度阈值，超过此值才认为是有效匹配
        @param num_repeat: 连续匹配帧的数量要求，默认为1
        @return: 检测到的回环帧对(i, j)，如果没有检测到则返回None
        """
        # 持续处理队列中的检索结果
        while self.being_processed > 0:
            # 调用内部检测函数
            x = self._detect_loop(thresh, num_repeat)
            # 如果检测到有效回环，立即返回
            if x is not None:
                return x

    def _detect_loop(self, thresh, num_repeat=1):
        """
        内部回环检测逻辑
        
        功能描述：
        从输出队列中获取一个检索结果，检查其是否满足回环检测条件
        
        @param thresh: 相似度分数阈值
        @param num_repeat: 连续匹配帧数量要求
        @return: 有效的回环帧对或None
        """
        # 确保有待处理的图像
        assert self.being_processed > 0
        
        # 从输出队列获取检索结果：i为当前帧，score为相似度分数，j为匹配帧
        i, (score, j, _) = self.out_queue.get()
        # 减少正在处理的计数
        self.being_processed -= 1
        
        # 如果相似度分数低于阈值，不认为是有效匹配
        if score < thresh:
            return
            
        # 确保当前帧序号大于匹配帧序号（时间先后顺序）
        assert i > j

        # 检查该边缘是否冗余：计算与已确认回环的距离
        dists_sq = [(np.square(i - a) + np.square(j - b)) for a,b in self.prev_loop_closes]
        # 如果距离最近的已确认回环太近，则认为是冗余的
        if min(dists_sq, default=np.inf) < np.square(self.NMS):
            return

        # 将该帧对添加到检索匹配列表中
        self.found.append((i, j))

        # 检查是否满足连续匹配的要求
        return self._repetition_check(i, num_repeat)

    def __call__(self, image, n):
        """
        将图像存储到帧缓冲区
        
        功能描述：
        接收图像数据并存储到内部缓冲区，等待后续处理
        
        @param image: 输入图像，必须是numpy数组格式
        @param n: 图像的帧序号
        """
        # 验证图像数据类型和格式
        assert isinstance(image, np.ndarray)  # 必须是numpy数组
        assert image.dtype == np.uint8        # 必须是8位无符号整数
        assert parse_shape(image, '_ _ RGB') == dict(RGB=3)  # 必须是RGB格式
        
        # 将图像存储到缓冲区，键为帧序号
        self.image_buffer[n] = image
    
    def close(self):
        """
        关闭DBoW检索进程和相关资源
        
        功能描述：
        安全地终止后台DBoW进程并等待其完全退出
        """
        # 终止DBoW检索进程
        self.proc.terminate()
        # 等待进程完全退出
        self.proc.join()
