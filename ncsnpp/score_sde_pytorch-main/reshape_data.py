import os
import numpy as np
from scipy import io
from PIL import Image
import cv2

# 文件夹路径
output_folder = 'dataset/true_data_3_ch_01_jpg/'

# 创建输出文件夹
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 读取.mat文件
data = io.loadmat('exported_data/true_data.mat')

# 假设.mat文件中包含的数据在键 'true_data' 中
true_data = data['true_data'].astype(np.float32)

print(true_data.max(), true_data.min())
# 确认数据形状
print("Original shape:", true_data.shape)  # 应该是 (12321, 63, 11)

# 重塑数据形状，确保与MATLAB的reshape行为一致
reshaped_data = np.reshape(true_data, (111, 111, 63), order='F')
# stack_data = np.stack([reshaped_data] * 3, axis=-1)
# print(stack_data.shape)
# 获取数据的最大值
maxval = 1.2e4

# 目标图像尺寸
target_size = (128, 128)

# 分离并保存每一帧
for i in range(reshaped_data.shape[2]):

    frame_data = reshaped_data[:, :, i]
    frame_data = np.stack([frame_data] * 3, axis=-1)
    print(frame_data.shape)
    # assert 0

    # 将数据归一化到0-maxval范围内，并转换为uint8类型
    frame_data = ((frame_data - frame_data.min()) / ((frame_data.max() - frame_data.min())) * maxval).astype(np.uint8)
    print(frame_data.min(), frame_data.max())
    # # 插值到目标尺寸
    resized_frame_data = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
    for c in range(3):  # 对于RGB三个通道
        resized_frame_data[:, :, c] = cv2.resize(frame_data[:, :, c], target_size, interpolation=cv2.INTER_LINEAR)
    print(resized_frame_data.shape)
    # assert 0

    # 保存为.mat文件
    # mat_filename = f'true_data_frame_{i+1}.mat'
    # mat_filepath = os.path.join(output_folder, mat_filename)
    # io.savemat(mat_filepath, {'frame': resized_frame_data})
    # # frame_jpg = frame_data.transpose(1, 2, 0)

    # # # # 保存为jpg文件
    jpg_filename = f'true_data_frame111_{i+1}.jpg'
    jpg_filepath = os.path.join(output_folder, jpg_filename)
    cv2.imwrite(jpg_filepath, resized_frame_data)

print("All frames have been resized and saved as jpg images successfully.")
