# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from PIL import Image
from torchvision import transforms as TF
import numpy as np


def load_and_preprocess_images_square(image_path_list, target_size=1024):
    """
    Load and preprocess images by center padding to square and resizing to target size.
    Also returns the position information of original pixels after transformation.

    Args:
        image_path_list (list): List of paths to image files
        target_size (int, optional): Target size for both width and height. Defaults to 518.

    Returns:
        tuple: (
            torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, target_size, target_size),
            torch.Tensor: Array of shape (N, 5) containing [x1, y1, x2, y2, width, height] for each image
        )

    Raises:
        ValueError: If the input list is empty
    """
    # Check for empty list
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    images = []
    original_coords = []  # Renamed from position_info to be more descriptive
    to_tensor = TF.ToTensor()

    for image_path in image_path_list:
        # Open image
        img = Image.open(image_path)

        # If there's an alpha channel, blend onto white background
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)

        # Convert to RGB
        img = img.convert("RGB")

        # Get original dimensions
        width, height = img.size

        # Make the image square by padding the shorter dimension
        max_dim = max(width, height)

        # Calculate padding
        left = (max_dim - width) // 2
        top = (max_dim - height) // 2

        # Calculate scale factor for resizing
        scale = target_size / max_dim

        # Calculate final coordinates of original image in target space
        x1 = left * scale
        y1 = top * scale
        x2 = (left + width) * scale
        y2 = (top + height) * scale

        # Store original image coordinates and scale
        original_coords.append(np.array([x1, y1, x2, y2, width, height]))

        # Create a new black square image and paste original
        square_img = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))
        square_img.paste(img, (left, top))

        # Resize to target size
        square_img = square_img.resize((target_size, target_size), Image.Resampling.BICUBIC)

        # Convert to tensor
        img_tensor = to_tensor(square_img)
        images.append(img_tensor)

    # Stack all images
    images = torch.stack(images)
    original_coords = torch.from_numpy(np.array(original_coords)).float()

    # Add additional dimension if single image to ensure correct shape
    if len(image_path_list) == 1:
        if images.dim() == 3:
            images = images.unsqueeze(0)
            original_coords = original_coords.unsqueeze(0)

    return images, original_coords


def load_and_preprocess_images(image_path_list, mode="crop"):
    """
    加载和预处理图像的快速启动函数，为模型输入做准备。
    该函数假设图像应具有相同的形状以便于批处理，但我们的模型也能很好地处理不同形状的图像。

    参数说明:
        image_path_list (list): 图像文件路径列表
        mode (str, optional): 预处理模式，可选 "crop" 或 "pad"
                             - "crop" (默认): 将宽度设置为518像素，必要时对高度进行中心裁剪
                             - "pad": 通过将最大尺寸设为518像素来保留所有像素，
                               并填充较小尺寸以达到正方形形状

    返回值:
        torch.Tensor: 预处理后的图像批次张量，形状为 (N, 3, H, W)

    异常:
        ValueError: 如果输入列表为空或模式无效

    注意事项:
        - 不同尺寸的图像将用白色填充（值=1.0）
        - 当图像具有不同形状时会打印警告
        - 当 mode="crop" 时：函数确保宽度=518像素，同时保持纵横比，
          如果高度大于518像素则进行中心裁剪
        - 当 mode="pad" 时：函数确保最大尺寸为518像素，同时保持纵横比，
          较小尺寸被填充以达到正方形形状(518x518)
        - 尺寸会被调整为14的倍数，以兼容模型要求
    """
    # 步骤1：检查输入列表是否为空
    if len(image_path_list) == 0:
        raise ValueError("至少需要1张图像")

    # 步骤2：验证预处理模式是否有效
    if mode not in ["crop", "pad"]:
        raise ValueError("模式必须是 'crop' 或 'pad'")

    # 初始化变量
    images = []  # 存储处理后的图像张量
    shapes = set()  # 记录不同的图像形状
    to_tensor = TF.ToTensor()  # 创建张量转换器
    target_size = 518  # 目标尺寸（518像素）

    # 步骤3：逐个处理所有图像并收集它们的形状信息
    for image_path in image_path_list:
        # 打开图像文件
        img = Image.open(image_path)

        # 处理带有透明通道的图像：将其合成到白色背景上
        if img.mode == "RGBA":
            # 创建白色背景
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            # 将透明图像合成到白色背景上
            img = Image.alpha_composite(background, img)

        # 转换为RGB模式（此步骤为透明区域分配白色）
        img = img.convert("RGB")

        # 获取原始图像尺寸
        width, height = img.size

        # 步骤4：根据不同模式计算新的尺寸
        if mode == "pad":
            # pad模式：使最大尺寸为518像素，同时保持纵横比
            if width >= height:
                new_width = target_size
                # 计算对应的高度，确保是14的倍数
                new_height = round(height * (new_width / width) / 14) * 14
            else:
                new_height = target_size
                # 计算对应的宽度，确保是14的倍数
                new_width = round(width * (new_height / height) / 14) * 14
        else:  # mode == "crop"
            # crop模式：将宽度设置为518像素
            new_width = target_size
            # 按比例计算高度，确保是14的倍数
            new_height = round(height * (new_width / width) / 14) * 14

        # 步骤5：使用双三次插值调整图像大小
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        # 转换为张量格式（值范围0-1）
        img = to_tensor(img)

        # 步骤6：仅在crop模式下，如果高度大于目标尺寸则进行中心裁剪
        if mode == "crop" and new_height > target_size:
            # 计算裁剪的起始位置（中心裁剪）
            start_y = (new_height - target_size) // 2
            # 执行裁剪操作
            img = img[:, start_y : start_y + target_size, :]

        # 步骤7：对于pad模式，填充图像以形成正方形
        if mode == "pad":
            # 计算需要填充的像素数
            h_padding = target_size - img.shape[1]  # 高度方向填充
            w_padding = target_size - img.shape[2]  # 宽度方向填充

            # 如果需要填充
            if h_padding > 0 or w_padding > 0:
                # 计算各方向的填充量（均匀分布）
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                # 使用白色（值=1.0）进行常量填充
                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )

        # 记录处理后的图像形状并添加到列表中
        shapes.add((img.shape[1], img.shape[2]))
        images.append(img)

    # 步骤8：检查并处理不同形状的图像
    # 理论上我们的模型也能很好地处理不同形状的图像
    if len(shapes) > 1:
        print(f"警告：发现不同形状的图像: {shapes}")
        
        # 找到最大的高度和宽度
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)

        # 对所有图像进行统一填充
        padded_images = []
        for img in images:
            # 计算每张图像需要的填充量
            h_padding = max_height - img.shape[1]
            w_padding = max_width - img.shape[2]

            # 如果需要填充
            if h_padding > 0 or w_padding > 0:
                # 计算各方向的填充量（居中填充）
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                # 使用白色进行填充
                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )
            padded_images.append(img)
        images = padded_images

    # 步骤9：将所有图像堆叠成一个批次张量
    images = torch.stack(images)

    # 步骤10：确保单张图像时的正确形状
    if len(image_path_list) == 1:
        # 验证形状是否为 (1, C, H, W)，如果是3维则添加批次维度
        if images.dim() == 3:
            images = images.unsqueeze(0)

    return images
