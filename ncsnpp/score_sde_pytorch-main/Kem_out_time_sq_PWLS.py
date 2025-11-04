from dataclasses import dataclass, field
import matplotlib.pyplot as plt
import io
import csv
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import importlib
import os
import functools
import itertools
import torch
import scipy.io as sio
from losses import get_optimizer
from models.ema import ExponentialMovingAverage

import torch.nn as nn
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_gan as tfgan
import tqdm
import io
import likelihood
import controllable_generation
from utils import restore_checkpoint
sns.set(font_scale=2)
sns.set(style="whitegrid")

import models
from models import utils as mutils
from models import ncsnv2
from models import ncsnpp
from models import ddpm as ddpm_model
from models import layerspp
from models import layers
from models import normalization
import sampling_time_PWLS
from likelihood import get_likelihood_fn
from sde_lib import VESDE, VPSDE, subVPSDE
from sampling_time_PWLS import (ReverseDiffusionPredictor, 
                      LangevinCorrector, 
                      EulerMaruyamaPredictor, 
                      AncestralSamplingPredictor, 
                      NoneCorrector, 
                      NonePredictor,
                      AnnealedLangevinDynamics)
import datasets

iter_number = sio.loadmat("/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/temp/it.mat")['it'][0, 0]
frame_num = sio.loadmat("/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/temp/frame.mat")['m'][0, 0]
prior_path = "/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/dataset/Kem_test_time/prior.mat"
prior_path2 = "/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/dataset/Kem_test_time/prior2.mat"

save_path = "./result_time"
if torch.cuda.is_available():
    device = torch.device('cuda:0')  # 指定第一个 GPU
    print(f"Using device: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device('cpu')
    print("CUDA not available, using CPU.")

# @title Load the score-based model
sde = 'VESDE' #@param ['VESDE', 'VPSDE', 'subVPSDE'] {"type": "string"}
if sde.lower() == 'vesde':   
  from configs.ve import pet_data_ncsnpp as configs
  # ckpt_filename = "/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exp_happy_3_29/checkpoints/checkpoint_1.pth"
  # ckpt_filename = "/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exp_happy_3_29/checkpoints/checkpoint_1.pth"
  # ckpt_filename = "/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exp_happy_3_28/checkpoints/checkpoint_1.pth"
  ckpt_filename = "/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exp_clinical/checkpoints/checkpoint_5.pth"



  print(ckpt_filename)
  config = configs.get_config()  
  sde = VESDE(sigma_min=config.model.sigma_min, sigma_max=config.model.sigma_max, N=config.model.num_scales)
  sampling_eps = 1e-5
elif sde.lower() == 'vpsde':
  from configs.vp import cifar10_ddpmpp_continuous as configs  
  ckpt_filename = "exp/vp/cifar10_ddpmpp_continuous/checkpoint_8.pth"
  config = configs.get_config()
  sde = VPSDE(beta_min=config.model.beta_min, beta_max=config.model.beta_max, N=config.model.num_scales)
  sampling_eps = 1e-3
elif sde.lower() == 'subvpsde':
  from configs.subvp import cifar10_ddpmpp_continuous as configs
  ckpt_filename = "exp/subvp/cifar10_ddpmpp_continuous/checkpoint_26.pth"
  config = configs.get_config()
  sde = subVPSDE(beta_min=config.model.beta_min, beta_max=config.model.beta_max, N=config.model.num_scales)
  sampling_eps = 1e-3
batch_size =  2#@param {"type":"integer"}
config.training.batch_size = batch_size
config.eval.batch_size = batch_size

random_seed = 0 #@param {"type": "integer"}

sigmas = mutils.get_sigmas(config)
scaler = datasets.get_data_scaler(config)
inverse_scaler = datasets.get_data_inverse_scaler(config)
score_model = mutils.create_model(config)

optimizer = get_optimizer(config, score_model.parameters())
ema = ExponentialMovingAverage(score_model.parameters(),
                               decay=config.model.ema_rate)
state = dict(step=0, optimizer=optimizer,
             model=score_model, ema=ema)

state = restore_checkpoint(ckpt_filename, state, config.device)
ema.copy_to(score_model.parameters())

#@title PC sampling
img_size = config.data.image_size
channels = config.data.num_channels
shape = (batch_size, channels, img_size, img_size)
predictor = ReverseDiffusionPredictor #@param ["EulerMaruyamaPredictor", "AncestralSamplingPredictor", "ReverseDiffusionPredictor", "None"] {"type": "raw"}
corrector = LangevinCorrector #@param ["LangevinCorrector", "AnnealedLangevinDynamics", "None"] {"type": "raw"}
snr = 0.001 #@param {"type": "number"}
print(snr)
# snr代表了信噪比，较小的snr是使用的噪声相对于信号的比例比较低，从而更注重生成图像的准确性。

n_steps =  1#@param {"type": "integer"}
probability_flow = False #@param {"type": "boolean"}
sampling_fn = sampling_time_PWLS.get_pc_sampler(sde, shape, predictor, corrector,
                                      inverse_scaler, snr, n_steps=n_steps,
                                      probability_flow=probability_flow,
                                      continuous=config.training.continuous,
                                      eps=sampling_eps, device=config.device)


from torchvision.utils import save_image


# 归一化逻辑
prior_img = sio.loadmat(prior_path)['data1']
prior_img2 = sio.loadmat(prior_path2)['data2']
max_prior = np.max(prior_img)
min_prior = np.min(prior_img)

max_prior2 = np.max(prior_img2)
min_prior2 = np.min(prior_img2)

print("Before diffusion Max-Min :", np.max(prior_img), np.min(prior_img))

prior_img = (prior_img - min_prior) / (max_prior - min_prior)
prior_img2 = (prior_img2 - np.min(prior_img2)) / (np.max(prior_img2) - np.min(prior_img2))

# save_image(torch.from_numpy(prior_img), f'/home/b110/code/ncsnpp/score_sde_pytorch-main/temp/prior_before_diff.png')  # 保存图片


T = iter_number
x, n = sampling_fn(score_model, prior_img1=prior_img, prior_img2=prior_img2, time_sq=T)
print(x.shape)

print("After diffusion Max-Min :", x.max(), x.min())

# 还原
xxx = x[0].cpu().numpy()
xxx2 = x[1].cpu().numpy()
xx = xxx * (max_prior - min_prior) + min_prior
xx2 = xxx2 * (max_prior2 - min_prior2) + min_prior2
 

print("After diffusion Max-Min and denoramlized :", np.max(xx), np.min(xx))

# save_image(torch.from_numpy(xxx), f'/home/b110/code/ncsnpp/score_sde_pytorch-main/result/img_gt/{frame_num}_Iter{iter_number}.png')  # 保存图片


sio.savemat('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/result/mat_gt/diffusion_out.mat', {'diffusion_out' : xx})
sio.savemat('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/result/mat_gt/diffusion_out2.mat', {'diffusion_out2' : xx2})
