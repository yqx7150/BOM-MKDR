import os
import numpy as np
import scipy.io
import cv2  # 用于插值
import torch
from torchvision.utils import save_image


# 文件夹路径
mat_folder = '//home/b110/code/PET_diff/dataset_ours_3_128/mat'
output_img_folder = './dataset_24_10_15/img'
output_mat_folder = './dataset_24_10_15/mat'

# 创建输出图片和修改后MAT文件的文件夹（如果不存在）
if not os.path.exists(output_img_folder):
    os.makedirs(output_img_folder)
if not os.path.exists(output_mat_folder):
    os.makedirs(output_mat_folder)

# 遍历文件夹中的每个mat文件
for mat_file in os.listdir(mat_folder):
    if mat_file.endswith('.mat'):
        # 加载mat文件
        mat_data = scipy.io.loadmat(os.path.join(mat_folder, mat_file))
        
        # 提取键为 'frame' 的图像数据
        image_data = mat_data['frame']
        
        # 归一化到 [0, 1] 范围
        image_data = (image_data - np.min(image_data)) / (np.max(image_data) - np.min(image_data))
        print(f"Original image shape: {image_data.shape}")
        
        # 使用OpenCV的resize函数进行插值
        # 转换为 (128, 128)，假设第三维是重复的灰度图层
        resized_image = cv2.resize(image_data, (128, 128))

        print(f"Resized image shape: {resized_image.shape}")
        
        # 生成三通道图像
        if len(resized_image.shape) == 2:  # 如果是二维图像
            resized_image = np.stack([resized_image] * 3, axis=-1)  # 将其扩展到三通道

        # 转换为torch张量并将通道从 (H, W, C) 变为 (C, H, W)
        tensor_image = torch.tensor(resized_image).permute(2, 0, 1)
        
        # 确保数据在 [0, 1] 范围内
        tensor_image = tensor_image.float()

        # 保存图像
        output_img_path = os.path.join(output_img_folder, mat_file.replace('.mat', '.png'))
        save_image(tensor_image, output_img_path)

        # 保存修改后的MAT文件
        output_mat_path = os.path.join(output_mat_folder, mat_file)
        modified_mat_data = {'frame': resized_image}  # 你可以保留其他键值对
        scipy.io.savemat(output_mat_path, modified_mat_data)

print(f"所有MAT文件处理并保存到: {output_img_folder} 和 {output_mat_folder}")
