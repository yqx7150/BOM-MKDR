import numpy as np
import matplotlib.pyplot as plt

# 读取 .np 文件
data = np.load("/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exp_happy_3_29/samples/iter_100000/sample.np")
data = data[1,:,:,1]
print(data.shape)
# 归一化到 0-255
data = (data - data.min()) / (data.max() - data.min()) * 255
data = data.astype(np.uint8)  # 转换为 8-bit 图像格式

# 保存为 PNG 图片
plt.imsave("output_image.png", data, cmap="gray")  # 灰度图
