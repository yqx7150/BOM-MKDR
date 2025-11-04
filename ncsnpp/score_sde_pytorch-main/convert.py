import os
import scipy.io
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def convert_mat_to_images(folder_path, output_folder):
    """
    将文件夹中的所有.mat文件转换为图片并保存
    
    参数:
        folder_path: 包含.mat文件的文件夹路径
        output_folder: 保存图片的输出文件夹路径
    """
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        if filename.endswith('.mat'):
            # 构建完整文件路径
            mat_filepath = os.path.join(folder_path, filename)
            
            try:
                # 加载.mat文件
                mat_data = scipy.io.loadmat(mat_filepath)
                
                # 假设.mat文件中包含一个128x128的矩阵，这里需要根据实际情况调整
                # 查找第一个符合条件的数组
                image_array = None
                for key in mat_data:
                    if isinstance(mat_data[key], np.ndarray) and mat_data[key].shape == (128, 128):
                        image_array = mat_data[key]
                        break
                
                if image_array is None:
                    print(f"警告: 在文件 {filename} 中未找到128x128的矩阵")
                    continue
                
                # 归一化数据到0-255范围
                normalized_array = ((image_array - image_array.min()) * (255.0 / (image_array.max() - image_array.min()))).astype(np.uint8)
                
                # 创建图像并保存
                image = Image.fromarray(normalized_array)
                
                # 生成输出文件名（保留原文件名，只更改扩展名）
                output_filename = os.path.splitext(filename)[0] + '.png'
                output_path = os.path.join(output_folder, output_filename)
                
                image.save(output_path)
                print(f"已转换: {filename} -> {output_filename}")
                
            except Exception as e:
                print(f"处理文件 {filename} 时出错: {str(e)}")

if __name__ == "__main__":
    # 设置输入文件夹和输出文件夹
    input_folder = '/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/dataset/aa_zubal_head_thorax'  # 替换为你的.mat文件所在文件夹
    output_folder = '/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/dataset/aa_zubal_head_thorax_png'   # 替换为你想要保存图片的文件夹
    
    convert_mat_to_images(input_folder, output_folder)