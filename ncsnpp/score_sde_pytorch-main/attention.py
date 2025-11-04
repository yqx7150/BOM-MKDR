import math
import torch
from torch import nn
import numpy as np
from torch.nn import init
from torch.nn import functional as F
# import config
from inspect import isfunction
from abc import abstractmethod
from numbers import Number
from tqdm import tqdm
import clip
from skimage.transform import radon, iradon
import torch.optim as optim



device = torch.device("cuda:0")


class CrossAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=None, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.scale = dim_head ** -0.5 if dim_head else (dim // heads) ** -0.5

        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)

        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x, K):
        """
        x: Input query tensor with shape (batch_size, channels, height, width).
        K: Input key-value tensor with shape (batch_size, channels, height, width).
        """
        b, c, h, w = x.shape
        seq_len = h * w  # Sequence length is height * width
        dim = c  # Channels become the dimensionality

        # Reshape x and K from (batch_size, channels, height, width) to (batch_size, seq_len, dim)
        x = x.view(b, c, seq_len).permute(0, 2, 1)  # (batch_size, seq_len, dim)
        K = K.view(b, c, seq_len).permute(0, 2, 1)  # (batch_size, seq_len, dim)

        # Linear projections for queries, keys, and values
        q = self.query(x).view(b, seq_len, self.heads, -1).transpose(1, 2)  # (batch_size, heads, seq_len, dim_head)
        k = self.key(K).view(b, seq_len, self.heads, -1).transpose(1, 2)    # (batch_size, heads, seq_len, dim_head)
        v = self.value(K).view(b, seq_len, self.heads, -1).transpose(1, 2)  # (batch_size, heads, seq_len, dim_head)

        # Scaled dot-product attention
        attn = torch.einsum('bhqd, bhkd -> bhqk', q, k) * self.scale  # (batch_size, heads, seq_len, seq_len)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Compute attention-weighted values
        out = torch.einsum('bhqk, bhvd -> bhqd', attn, v)  # (batch_size, heads, seq_len, dim_head)
        out = out.transpose(1, 2).contiguous().view(b, seq_len, -1)  # (batch_size, seq_len, dim)

        # Final linear projection back to original dimension
        out = self.proj(out)
        out = self.proj_drop(out)

        # Reshape back to (batch_size, channels, height, width)
        out = out.permute(0, 2, 1).view(b, c, h, w)
        return out
    
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from scipy.io import loadmat

# 数据集path
# DATASET_ROOT = "/home/b110/code/GMX/datasets/GMX/SIAT500data-singlecoil/data1"
DATASET_ROOT = "./dataset_10_9"
# 测试集path
# TEST_DATASET_ROOT = "/home/b110/code/GMX/datasets/GMX/SIAT500data-singlecoil/data2"
TEST_DATASET_ROOT = "./dataset_10_9"


class PetDataset(Dataset):
    def __init__(self, root, augment=None):
        super().__init__()
        self.data_names = np.array([root + "/" + x for x in os.listdir(root)])
        self.augment = None

    def __getitem__(self, index):
        Pet_frame_input = loadmat(self.data_names[index])['frame']
        Pet_frame = np.array(Pet_frame_input[:, :, :], dtype=np.float32)

        return Pet_frame

    def __len__(self):
        return len(self.data_names)

    def __len__(self):
        return len(self.data_names)


# 定义超参数
batch_size = 2
learning_rate = 1e-4
num_epochs = 1000

# 创建数据集和数据加载器
train_dataset = PetDataset(DATASET_ROOT)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# 假设测试集不需要 shuffle
test_dataset = PetDataset(TEST_DATASET_ROOT)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# 假设模型已经定义好
model = CrossAttention(dim=64, heads=8)  # 具体的维度需要根据实际情况设置
model.to(device)  # 将模型加载到 GPU 上

# 定义损失函数和优化器
criterion = torch.nn.MSELoss()  # 假设是回归任务，你可以根据任务修改
optimizer = optim.Adam(model.parameters(), lr=learning_rate)



for epoch in range(num_epochs):
    model.train()  # 设置为训练模式
    running_loss = 0.0

    for i, inputs in enumerate(train_loader):
        inputs = inputs.to(device)  # 加载到 GPU

        # 假设 K 是某种形式的 key 输入 (可以是数据的一部分或生成的内容)
        K = inputs  # 根据您的实际需求修改

        # 前向传播
        optimizer.zero_grad()
        outputs = model(inputs, K)
        
        # 假设与输入做对比计算损失
        loss = criterion(outputs, inputs)
        
        # 反向传播和优化
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if i % 10 == 0:  # 每 10 个 batch 输出一次损失
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

    # 进行测试集评估（可选）
    model.eval()  # 评估模式，关闭 dropout
    with torch.no_grad():
        test_loss = 0.0
        for inputs in test_loader:
            inputs = inputs.to(device)
            K = inputs  # 同样处理 K
            outputs = model(inputs, K)
            loss = criterion(outputs, inputs)
            test_loss += loss.item()
        
        print(f'Test Loss after Epoch {epoch+1}: {test_loss / len(test_loader):.4f}')
