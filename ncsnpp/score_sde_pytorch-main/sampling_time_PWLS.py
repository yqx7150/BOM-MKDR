# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: skip-file
# pytype: skip-file
"""Various sampling methods."""
import functools

import torch
import numpy as np
import abc
import scipy.io as io
from models.utils import from_flattened_numpy, to_flattened_numpy, get_score_fn
from scipy import integrate
import sde_lib
from models import utils as mutils

_CORRECTORS = {}
_PREDICTORS = {}


def register_predictor(cls=None, *, name=None):
  """A decorator for registering predictor classes."""

  def _register(cls):
    if name is None:
      local_name = cls.__name__
    else:
      local_name = name
    if local_name in _PREDICTORS:
      raise ValueError(f'Already registered model with name: {local_name}')
    _PREDICTORS[local_name] = cls
    return cls

  if cls is None:
    return _register
  else:
    return _register(cls)


def register_corrector(cls=None, *, name=None):
  """A decorator for registering corrector classes."""

  def _register(cls):
    if name is None:
      local_name = cls.__name__
    else:
      local_name = name
    if local_name in _CORRECTORS:
      raise ValueError(f'Already registered model with name: {local_name}')
    _CORRECTORS[local_name] = cls
    return cls

  if cls is None:
    return _register
  else:
    return _register(cls)


def get_predictor(name):
  return _PREDICTORS[name]


def get_corrector(name):
  return _CORRECTORS[name]


def get_sampling_fn(config, sde, shape, inverse_scaler, eps):
  """Create a sampling function.

  Args:
    config: A `ml_collections.ConfigDict` object that contains all configuration information.
    sde: A `sde_lib.SDE` object that represents the forward SDE.
    shape: A sequence of integers representing the expected shape of a single sample.
    inverse_scaler: The inverse data normalizer function.
    eps: A `float` number. The reverse-time SDE is only integrated to `eps` for numerical stability.

  Returns:
    A function that takes random states and a replicated training state and outputs samples with the
      trailing dimensions matching `shape`.
  """

  sampler_name = config.sampling.method
  # Probability flow ODE sampling with black-box ODE solvers
  if sampler_name.lower() == 'ode':
    sampling_fn = get_ode_sampler(sde=sde,
                                  shape=shape,
                                  inverse_scaler=inverse_scaler,
                                  denoise=config.sampling.noise_removal,
                                  eps=eps,
                                  device=config.device)
  # Predictor-Corrector sampling. Predictor-only and Corrector-only samplers are special cases.
  elif sampler_name.lower() == 'pc':
    predictor = get_predictor(config.sampling.predictor.lower())
    corrector = get_corrector(config.sampling.corrector.lower())
    sampling_fn = get_pc_sampler(sde=sde,
                                 shape=shape,
                                 predictor=predictor,
                                 corrector=corrector,
                                 inverse_scaler=inverse_scaler,
                                 snr=config.sampling.snr,
                                 n_steps=config.sampling.n_steps_each,
                                 probability_flow=config.sampling.probability_flow,
                                 continuous=config.training.continuous,
                                 denoise=config.sampling.noise_removal,
                                 eps=eps,
                                 device=config.device)
  else:
    raise ValueError(f"Sampler name {sampler_name} unknown.")

  return sampling_fn


class Predictor(abc.ABC):
  """The abstract class for a predictor algorithm."""

  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__()
    self.sde = sde
    # Compute the reverse SDE/ODE
    self.rsde = sde.reverse(score_fn, probability_flow)
    self.score_fn = score_fn

  @abc.abstractmethod
  def update_fn(self, x, t):
    """One update of the predictor.

    Args:
      x: A PyTorch tensor representing the current state
      t: A Pytorch tensor representing the current time step.

    Returns:
      x: A PyTorch tensor of the next state.
      x_mean: A PyTorch tensor. The next state without random noise. Useful for denoising.
    """
    pass


class Corrector(abc.ABC):
  """The abstract class for a corrector algorithm."""

  def __init__(self, sde, score_fn, snr, n_steps):
    super().__init__()
    self.sde = sde
    self.score_fn = score_fn
    self.snr = snr
    self.n_steps = n_steps

  @abc.abstractmethod
  def update_fn(self, x, t):
    """One update of the corrector.

    Args:
      x: A PyTorch tensor representing the current state
      t: A PyTorch tensor representing the current time step.

    Returns:
      x: A PyTorch tensor of the next state.
      x_mean: A PyTorch tensor. The next state without random noise. Useful for denoising.
    """
    pass


@register_predictor(name='euler_maruyama')
class EulerMaruyamaPredictor(Predictor):
  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__(sde, score_fn, probability_flow)

  def update_fn(self, x, t):
    dt = -1. / self.rsde.N
    z = torch.randn_like(x)
    drift, diffusion = self.rsde.sde(x, t)
    x_mean = x + drift * dt
    x = x_mean + diffusion[:, None, None, None] * np.sqrt(-dt) * z
    return x, x_mean


@register_predictor(name='reverse_diffusion')
class ReverseDiffusionPredictor(Predictor):
  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__(sde, score_fn, probability_flow)

  def update_fn(self, x, t):
    f, G = self.rsde.discretize(x, t)
    z = torch.randn_like(x)
    x_mean = x - f
    x = x_mean + G[:, None, None, None] * z
    return x, x_mean


@register_predictor(name='ancestral_sampling')
class AncestralSamplingPredictor(Predictor):
  """The ancestral sampling predictor. Currently only supports VE/VP SDEs."""

  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__(sde, score_fn, probability_flow)
    if not isinstance(sde, sde_lib.VPSDE) and not isinstance(sde, sde_lib.VESDE):
      raise NotImplementedError(f"SDE class {sde.__class__.__name__} not yet supported.")
    assert not probability_flow, "Probability flow not supported by ancestral sampling"

  def vesde_update_fn(self, x, t):
    sde = self.sde
    timestep = (t * (sde.N - 1) / sde.T).long()
    sigma = sde.discrete_sigmas[timestep]
    adjacent_sigma = torch.where(timestep == 0, torch.zeros_like(t), sde.discrete_sigmas.to(t.device)[timestep - 1])
    score = self.score_fn(x, t)
    x_mean = x + score * (sigma ** 2 - adjacent_sigma ** 2)[:, None, None, None]
    std = torch.sqrt((adjacent_sigma ** 2 * (sigma ** 2 - adjacent_sigma ** 2)) / (sigma ** 2))
    noise = torch.randn_like(x)
    x = x_mean + std[:, None, None, None] * noise
    return x, x_mean

  def vpsde_update_fn(self, x, t):
    sde = self.sde
    timestep = (t * (sde.N - 1) / sde.T).long()
    beta = sde.discrete_betas.to(t.device)[timestep]
    score = self.score_fn(x, t)
    x_mean = (x + beta[:, None, None, None] * score) / torch.sqrt(1. - beta)[:, None, None, None]
    noise = torch.randn_like(x)
    x = x_mean + torch.sqrt(beta)[:, None, None, None] * noise
    return x, x_mean

  def update_fn(self, x, t):
    if isinstance(self.sde, sde_lib.VESDE):
      return self.vesde_update_fn(x, t)
    elif isinstance(self.sde, sde_lib.VPSDE):
      return self.vpsde_update_fn(x, t)


@register_predictor(name='none')
class NonePredictor(Predictor):
  """An empty predictor that does nothing."""

  def __init__(self, sde, score_fn, probability_flow=False):
    pass

  def update_fn(self, x, t):
    return x, x


@register_corrector(name='langevin')
class LangevinCorrector(Corrector):
  def __init__(self, sde, score_fn, snr, n_steps):
    super().__init__(sde, score_fn, snr, n_steps)
    if not isinstance(sde, sde_lib.VPSDE) \
        and not isinstance(sde, sde_lib.VESDE) \
        and not isinstance(sde, sde_lib.subVPSDE):
      raise NotImplementedError(f"SDE class {sde.__class__.__name__} not yet supported.")

  def update_fn(self, x, t):
    sde = self.sde
    score_fn = self.score_fn
    n_steps = self.n_steps
    target_snr = self.snr
    if isinstance(sde, sde_lib.VPSDE) or isinstance(sde, sde_lib.subVPSDE):
      timestep = (t * (sde.N - 1) / sde.T).long()
      alpha = sde.alphas.to(t.device)[timestep]
    else:
      alpha = torch.ones_like(t)

    for i in range(n_steps):
      grad = score_fn(x, t)
      noise = torch.randn_like(x)
      grad_norm = torch.norm(grad.reshape(grad.shape[0], -1), dim=-1).mean()
      noise_norm = torch.norm(noise.reshape(noise.shape[0], -1), dim=-1).mean()
      step_size = (target_snr * noise_norm / grad_norm) ** 2 * 2 * alpha
      x_mean = x + step_size[:, None, None, None] * grad
      x = x_mean + torch.sqrt(step_size * 2)[:, None, None, None] * noise

    return x, x_mean


@register_corrector(name='ald')
class AnnealedLangevinDynamics(Corrector):
  """The original annealed Langevin dynamics predictor in NCSN/NCSNv2.

  We include this corrector only for completeness. It was not directly used in our paper.
  """

  def __init__(self, sde, score_fn, snr, n_steps):
    super().__init__(sde, score_fn, snr, n_steps)
    if not isinstance(sde, sde_lib.VPSDE) \
        and not isinstance(sde, sde_lib.VESDE) \
        and not isinstance(sde, sde_lib.subVPSDE):
      raise NotImplementedError(f"SDE class {sde.__class__.__name__} not yet supported.")

  def update_fn(self, x, t):
    sde = self.sde
    score_fn = self.score_fn
    n_steps = self.n_steps
    target_snr = self.snr
    if isinstance(sde, sde_lib.VPSDE) or isinstance(sde, sde_lib.subVPSDE):
      timestep = (t * (sde.N - 1) / sde.T).long()
      alpha = sde.alphas.to(t.device)[timestep]
    else:
      alpha = torch.ones_like(t)

    std = self.sde.marginal_prob(x, t)[1]

    for i in range(n_steps):
      grad = score_fn(x, t)
      noise = torch.randn_like(x)
      step_size = (target_snr * std) ** 2 * 2 * alpha
      x_mean = x + step_size[:, None, None, None] * grad
      x = x_mean + noise * torch.sqrt(step_size * 2)[:, None, None, None]

    return x, x_mean


@register_corrector(name='none')
class NoneCorrector(Corrector):
  """An empty corrector that does nothing."""

  def __init__(self, sde, score_fn, snr, n_steps):
    pass

  def update_fn(self, x, t):
    return x, x


def shared_predictor_update_fn(x, t, sde, model, predictor, probability_flow, continuous):
  """A wrapper that configures and returns the update function of predictors."""
  score_fn = mutils.get_score_fn(sde, model, train=False, continuous=continuous)
  if predictor is None:
    # Corrector-only sampler
    predictor_obj = NonePredictor(sde, score_fn, probability_flow)
  else:
    predictor_obj = predictor(sde, score_fn, probability_flow)
  return predictor_obj.update_fn(x, t)


def shared_corrector_update_fn(x, t, sde, model, corrector, continuous, snr, n_steps):
  """A wrapper tha configures and returns the update function of correctors."""
  score_fn = mutils.get_score_fn(sde, model, train=False, continuous=continuous)
  if corrector is None:
    # Predictor-only sampler
    corrector_obj = NoneCorrector(sde, score_fn, snr, n_steps)
  else:
    corrector_obj = corrector(sde, score_fn, snr, n_steps)
  return corrector_obj.update_fn(x, t)

from torchvision.utils import save_image
def forward_project(ig_mask,
                    x0: np.ndarray,
                    G_matrix,
                    attn_fac: np.ndarray,
                    scatter_factor: float = 0.2) -> np.ndarray:
    """
    将单个图像域数据 x0 投影到投影域，并添加衰减+散射 (NumPy 实现)
    
    参数：
        x0             : np.ndarray, shape [128, 128] - 输入图像
        G              : scipy.sparse 或 np.ndarray, shape (nbins, 12321)
                         - 系统矩阵 (nbins x 111*111)
        attn_fac       : np.ndarray, shape (nbins,) 
                         - 衰减因子 exp(-G·u)
        scatter_factor : float, 散射比例 (0.2)
    
    返回：
        y0             : np.ndarray, shape (nbins,) - 投影数据
    """
    # 1. 中心裁剪为 111×111
    crop_start = (128 - 111) // 2  # (128-111)/2 = 8.5 -> 8
    img_crop = x0[crop_start:crop_start+111, crop_start:crop_start+111]
    

    ig_mask_flatten = ig_mask.flatten(order='F')  # (12321, 1)
    # 2. 列优先展平 (与MATLAB一致)
    vec = img_crop.reshape(-1, order='F')  # 形状 (12321,)
    vec = np.expand_dims(vec, axis=1)      # 形状 (12321, 1)

    idx = np.nonzero(ig_mask_flatten)[0] 
    
    # 3. 前向投影 (使用稀疏矩阵乘法)
    # print(G_matrix.shape, vec[ig_mask].shape)
    if hasattr(G_matrix, 'dot'):  # 支持稀疏矩阵
        proj = G_matrix.dot(vec[idx, :])

    else:  # 或者使用密集矩阵乘法
        proj = np.dot(G_matrix, vec[idx, :])
    
    # 4. 应用衰减因子
    atten = attn_fac * proj
    
    # 5. 添加散射背景
    # ri = np.mean(atten) * scatter_factor
    ri = scatter_factor
    
    y0 = atten + ri
    return y0
def DCall(ig_mask, x, y_meas, G_matrix, ai, ri, alpha=0.01, img_shape=(128,128)):
    """
    参数：
        ig_mask: 布尔掩码 (H_mask, W_mask)
        x: 原始估计图像 (H_full, W_full)
        y_meas: 投影测量 (nbins,)
        G_matrix: scipy.sparse 矩阵 (nbins, n_masked_voxels)
        ai, ri: 前投影函数参数
        alpha: 融合系数
        img_shape: 完整图像大小 (H_full, W_full)
    返回：
        x_corrected: 校正后图像 (H_full, W_full)
    """
    # 1. 前向投影 -> y_pred [大小为 nbins]
    y_pred = forward_project(ig_mask, x, G_matrix, ai, ri)
    
    # 2. 计算比例因子 ratio [大小为 nbins]
    mask_pred = y_pred > 1e-6
    ratio = np.ones_like(y_meas)
    ratio[mask_pred] = y_meas[mask_pred] / (y_pred[mask_pred] + 1e-8)
    
    # 3. 反投影校正因子 [大小为 8945]
    image_factor_masked = G_matrix.T.dot(ratio).ravel()  # 确保一维数组
    
    # 4. 创建展平掩码 [大小为 12321]
    if ig_mask.dtype != bool:
      ig_mask = ig_mask.astype(bool)
    flat_mask = ig_mask.flatten(order='F')   # 默认C顺序展平
    
    # 验证尺寸一致性
    if flat_mask.sum() != image_factor_masked.size:
        raise ValueError(
            f"掩码True数量({flat_mask.sum()})与G矩阵列数({image_factor_masked.size})不匹配"
        )
    
    # 5. 将校正因子填充到掩码位置
    roi_flat = np.ones(flat_mask.shape, dtype=np.float32)
    roi_flat[flat_mask] = image_factor_masked  # 精确填充8945个值
    
    # 6. 重塑为原始ROI形状 [111x111]
    roi_factor = roi_flat.reshape((111, 111), order='F')
    # 7. 创建完整校正图 [128x128]
    corrected_map = np.ones(img_shape, dtype=np.float32)
    
    # 计算ROI在完整图像中的位置 (居中)
    start_r = (img_shape[0] - roi_factor.shape[0]) // 2
    start_c = (img_shape[1] - roi_factor.shape[1]) // 2
    end_r = start_r + roi_factor.shape[0]
    end_c = start_c + roi_factor.shape[1]
    
    # 嵌入校正因子
    corrected_map[start_r:end_r, start_c:end_c] = roi_factor
    
    # 8. 应用校正并确保非负
    x_corr = x * ((1 - alpha) + alpha * corrected_map)
    return np.clip(x_corr, 0, None)

def DC(ig_mask, x, y_meas, G_matrix, ai, ri, alpha=0.3):
    """
    NumPy 实现的投影域校正保真方法
    
    参数：
        x: 当前图像估计 [H, W] 或 [B, H, W]
        y_meas: 测量投影数据 [nbins] 或 [B, nbins]
        forward_project: 前向投影函数（兼容NumPy）
        alpha: 融合系数 (0.1-0.5)
    
    返回：
        x_corrected: 校正后的图像
    """
    # 1. 当前图像的前向投影
    y_pred = forward_project(ig_mask, x, G_matrix, ai, ri)
    # 2. 计算投影域校正因子
    # 创建掩码避免除零错误
    mask = y_pred > 1e-6
    ratio = np.ones_like(y_meas)
    
    # 安全计算比例因子
    ratio[mask] = y_meas[mask] / (y_pred[mask] + 1e-8)
    # 3. 计算平均比例因子（按样本计算）
    mean_ratio = np.mean(ratio) 
    # else:  # 批次情况
    #     mean_ratio = np.mean(ratio, axis=1)  # 每个样本的平均值
    #     mean_ratio = mean_ratio[:, np.newaxis, np.newaxis]  # 扩展维度用于广播
    # image_factor_flat = G_matrix.T.dot(ratio) 
    image_factor_flat = mean_ratio 

    # 4. 应用校正因子
    # 校正公式: x_corrected = x * [(1-α) + α * mean_ratio]
    correction_factor = (1 - alpha) + alpha * image_factor_flat
    x_corrected = x * correction_factor
    # 5. 非负约束
    x_corrected = np.clip(x_corrected, 0, None)

    return x_corrected

def padding_torch(x_Ka_dc, alpha_dc):
    """
    将两个 128x128 的 NumPy 数组转换为 PyTorch 张量 [2, 3, 128, 128]
    
    参数:
        x_Ka_dc: 第一个数组 (128, 128)
        alpha_dc: 第二个数组 (128, 128)
    
    返回:
        x0: PyTorch 张量 [2, 3, 128, 128]
    """
    # 1. 将输入转换为 PyTorch 张量
    x_Ka_tensor =  torch.from_numpy(x_Ka_dc).float()
    alpha_tensor = torch.from_numpy(alpha_dc).float()
    
    # 2. 将单通道扩展为三通道 (重复三次)
    # [128,128] -> [3,128,128]
    x_Ka_3ch = x_Ka_tensor.unsqueeze(0).expand(3, -1, -1)
    alpha_3ch = alpha_tensor.unsqueeze(0).expand(3, -1, -1)
    # 
    # # 3. 计算填充尺寸 (128-111=17，对称填充)
    # pad_total = 128 - 111
    # pad_left = pad_total // 2
    # pad_right = pad_total - pad_left
    # 
    # # 4. 创建填充操作 (高度和宽度对称填充)
    # padding = (pad_left, pad_right, pad_left, pad_right)  # (左, 右, 上, 下)
    # pad_fn = torch.nn.ZeroPad2d(padding)
    # 
    # # 5. 应用填充
    # x_Ka_padded = pad_fn(x_Ka_3ch)
    # alpha_padded = pad_fn(alpha_3ch)
    # 
    # # 6. 堆叠两个张量创建批次维度
    # # 第一个批次: x_Ka_dc, 第二个批次: alpha_dc
    # x0 = torch.stack([x_Ka_padded, alpha_padded], dim=0)
    x0 = torch.stack([x_Ka_3ch, alpha_3ch], dim=0)
    return x0

def get_pc_sampler(sde, shape, predictor, corrector, inverse_scaler, snr,
                   n_steps=1, probability_flow=False, continuous=False,
                   denoise=True, eps=1e-3, device='cuda'):
  """Create a Predictor-Corrector (PC) sampler.

  Args:
    sde: An `sde_lib.SDE` object representing the forward SDE.
    shape: A sequence of integers. The expected shape of a single sample.
    predictor: A subclass of `sampling.Predictor` representing the predictor algorithm.
    corrector: A subclass of `sampling.Corrector` representing the corrector algorithm.
    inverse_scaler: The inverse data normalizer.
    snr: A `float` number. The signal-to-noise ratio for configuring correctors.
    n_steps: An integer. The number of corrector steps per predictor update.
    probability_flow: If `True`, solve the reverse-time probability flow ODE when running the predictor.
    continuous: `True` indicates that the score model was continuously trained.
    denoise: If `True`, add one-step denoising to the final samples.
    eps: A `float` number. The reverse-time SDE and ODE are integrated to `epsilon` to avoid numerical issues.
    device: PyTorch device.

  Returns:
    A sampling function that returns samples and the number of function evaluations during sampling.
  """
  # Create predictor & corrector update functions
  predictor_update_fn = functools.partial(shared_predictor_update_fn,
                                          sde=sde,
                                          predictor=predictor,
                                          probability_flow=probability_flow,
                                          continuous=continuous)
  corrector_update_fn = functools.partial(shared_corrector_update_fn,
                                          sde=sde,
                                          corrector=corrector,
                                          continuous=continuous,
                                          snr=snr,
                                          n_steps=n_steps)

  def pc_sampler(model, prior_img1, prior_img2, time_sq):
    """ The PC sampler funciton.

    Args:
      model: A score model.
    Returns:
      Samples, number of function evaluations.
    """
    with torch.no_grad():
      import os
      def toNumpy(tensor):
            return tensor.cpu().numpy()
      def toTensor(array):
          return torch.from_numpy(array).cuda()
      # Initial sample
      # prior_img = io.loadmat(prior_img_path)['data']
      x = sde.prior_sampling(shape).to(device)
      x[0, :, :, :] = torch.from_numpy(prior_img1.astype(np.float32)).to(x.device)
      x[1, :, :, :] = torch.from_numpy(prior_img2.astype(np.float32)).to(x.device)

      timesteps = torch.linspace(sde.T, eps, sde.N, device=device)

      
      for i in range(200):
        t = timesteps[i]
        vec_t = torch.ones(shape[0], device=t.device) * t
        # x, x_mean = corrector_update_fn(x, vec_t, model=model)
        x0, x01 = predictor_update_fn(x, vec_t, model=model)
        # x0 : [2, 3, 128, 128]

        # 在这里对 x0 进行前向投影：
        # 1. 首先将x0中心裁剪为111x111，在变为列向量12321x1（与matlab行列保持一致）
        # 2. 将列向量进行前向投影转换为投影域数据 y0，并且乘上衰减因子和散射事件等
        system_matrix = io.loadmat('/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/exported_data/sin.mat')
        
        G_matrix = system_matrix['G_matrix']
        ai       = system_matrix['ai']
        ri       = system_matrix['ri']
        sinogram = system_matrix['yi']
        ig_mask  = system_matrix['ig_mask']


        # DC
        x_Ka  = np.squeeze(toNumpy(x0[0, 0, :, :]))
        alpha = np.squeeze(toNumpy(x0[1, 0, :, :]))  # 128, 128

        
        x_Ka_dc  = DC(ig_mask, x_Ka,  sinogram, G_matrix, ai, ri)
        alpha_dc = DC(ig_mask, alpha, sinogram, G_matrix, ai, ri)

        x0 = padding_torch(x_Ka_dc, alpha_dc)
        x0 = torch.tensor(x0, device=t.device)

        # x0, x01 = corrector_update_fn(x0, vec_t, model=model)   
        # 
        # # DC
        # x_Ka  = np.squeeze(toNumpy(x0[0, 0, :, :]))
        # alpha = np.squeeze(toNumpy(x0[1, 0, :, :]))  # 128, 128
        # 
        # x_Ka_dc  = DC(ig_mask, x_Ka,  sinogram, G_matrix, ai, ri)
        # alpha_dc = DC(ig_mask, alpha, sinogram, G_matrix, ai, ri)
        # 
        # x0 = padding_torch(x_Ka_dc, alpha_dc)

        if i % 100 == 0 or i == 2 or i == 15 or i == 60 or i == 80:
          save_image(x0, f'/home/lqg/Desktop/ncsnpp/score_sde_pytorch-main/result/img_gt/diffusion_Iter{i}.png')  # 保存图片
        if (i + 1) % 200 == 0 : 
          print("diffusion step : ", i+1)

      return inverse_scaler(x01 if denoise else x0), sde.N * (n_steps + 1)

  return pc_sampler


def get_ode_sampler(sde, shape, inverse_scaler,
                    denoise=False, rtol=1e-5, atol=1e-5,
                    method='RK45', eps=1e-3, device='cuda'):
  """Probability flow ODE sampler with the black-box ODE solver.

  Args:
    sde: An `sde_lib.SDE` object that represents the forward SDE.
    shape: A sequence of integers. The expected shape of a single sample.
    inverse_scaler: The inverse data normalizer.
    denoise: If `True`, add one-step denoising to final samples.
    rtol: A `float` number. The relative tolerance level of the ODE solver.
    atol: A `float` number. The absolute tolerance level of the ODE solver.
    method: A `str`. The algorithm used for the black-box ODE solver.
      See the documentation of `scipy.integrate.solve_ivp`.
    eps: A `float` number. The reverse-time SDE/ODE will be integrated to `eps` for numerical stability.
    device: PyTorch device.

  Returns:
    A sampling function that returns samples and the number of function evaluations during sampling.
  """

  def denoise_update_fn(model, x):
    score_fn = get_score_fn(sde, model, train=False, continuous=True)
    # Reverse diffusion predictor for denoising
    predictor_obj = ReverseDiffusionPredictor(sde, score_fn, probability_flow=False)
    vec_eps = torch.ones(x.shape[0], device=x.device) * eps
    _, x = predictor_obj.update_fn(x, vec_eps)
    return x

  def drift_fn(model, x, t):
    """Get the drift function of the reverse-time SDE."""
    score_fn = get_score_fn(sde, model, train=False, continuous=True)
    rsde = sde.reverse(score_fn, probability_flow=True)
    return rsde.sde(x, t)[0]

  def ode_sampler(model, z=None):
    """The probability flow ODE sampler with black-box ODE solver.

    Args:
      model: A score model.
      z: If present, generate samples from latent code `z`.
    Returns:
      samples, number of function evaluations.
    """
    with torch.no_grad():
      # Initial sample
      if z is None:
        # If not represent, sample the latent code from the prior distibution of the SDE.
        x = sde.prior_sampling(shape).to(device)
      else:
        x = z

      def ode_func(t, x):
        x = from_flattened_numpy(x, shape).to(device).type(torch.float32)
        vec_t = torch.ones(shape[0], device=x.device) * t
        drift = drift_fn(model, x, vec_t)
        return to_flattened_numpy(drift)

      # Black-box ODE solver for the probability flow ODE
      solution = integrate.solve_ivp(ode_func, (sde.T, eps), to_flattened_numpy(x),
                                     rtol=rtol, atol=atol, method=method)
      nfe = solution.nfev
      x = torch.tensor(solution.y[:, -1]).reshape(shape).to(device).type(torch.float32)

      # Denoising is equivalent to running one predictor step without adding noise
      if denoise:
        x = denoise_update_fn(model, x)

      x = inverse_scaler(x)
      return x, nfe

  return ode_sampler
