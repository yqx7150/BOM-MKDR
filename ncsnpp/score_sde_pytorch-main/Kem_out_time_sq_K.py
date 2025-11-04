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
import sampling_time
from likelihood import get_likelihood_fn
from sde_lib import VESDE, VPSDE, subVPSDE
from sampling_time import (ReverseDiffusionPredictor, 
                      LangevinCorrector, 
                      EulerMaruyamaPredictor, 
                      AncestralSamplingPredictor, 
                      NoneCorrector, 
                      NonePredictor,
                      AnnealedLangevinDynamics)
import datasets

iter_number = sio.loadmat("/home/b110/code/ncsnpp/score_sde_pytorch-main/temp/it.mat")['it'][0, 0]
frame_num = sio.loadmat("/home/b110/code/ncsnpp/score_sde_pytorch-main/temp/frame_num.mat")['frame_num'][0, 0]
prior_path = "/home/b110/code/ncsnpp/score_sde_pytorch-main/dataset/Kem_test_time/prior.mat"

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
  ckpt_filename = "/home/b110/code/ncsnpp/score_sde_pytorch-main/exp/checkpoints/checkpoint_1.pth"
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
snr = 0.16 #@param {"type": "number"}
n_steps =  1#@param {"type": "integer"}
probability_flow = False #@param {"type": "boolean"}
sampling_fn = sampling_time.get_pc_sampler(sde, shape, predictor, corrector,
                                      inverse_scaler, snr, n_steps=n_steps,
                                      probability_flow=probability_flow,
                                      continuous=config.training.continuous,
                                      eps=sampling_eps, device=config.device)


from torchvision.utils import save_image


# 归一化逻辑
prior_img = sio.loadmat(prior_path)['data']


max_prior = np.max(prior_img)
min_prior = np.min(prior_img)
prior_img = (prior_img - min_prior) / (max_prior - min_prior)


save_image(torch.from_numpy(prior_img), f'/home/b110/code/ncsnpp/score_sde_pytorch-main/temp/prior_before_diff.png')  # 保存图片

# Max_item = np.max(prior_img[0, :, :])
# prior_img = prior_img / Max_item

T = 1000
x, n = sampling_fn(score_model, prior_img=prior_img, time_sq=T)
print(x.shape)


# 还原
xx = x[0].cpu().numpy()
xx = xx * (max_prior - min_prior) + min_prior






save_image(torch.from_numpy(xx), f'/home/b110/code/ncsnpp/score_sde_pytorch-main/result/img_time/{frame_num}_Iter{iter_number}.png')  # 保存图片

sio.savemat('/home/b110/code/ncsnpp/score_sde_pytorch-main/result/mat_time/diffusion_out.mat', {'data' : xx})
