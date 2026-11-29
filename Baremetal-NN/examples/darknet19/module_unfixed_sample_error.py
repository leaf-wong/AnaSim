from builtins import print

import math
import numpy as np
import random
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from function import FakeQuantize, interp


def calcScaleZeroPoint(min_val, max_val, num_bits=9):
    qmin = 0.
    qmax = 2. ** num_bits - 1.
    scale = (max_val - min_val) / (qmax - qmin)

    zero_point = qmax - max_val / scale

    if zero_point < qmin:
        zero_point = torch.tensor([qmin], dtype=torch.float32).to(min_val.device)
    elif zero_point > qmax:
        # zero_point = qmax
        zero_point = torch.tensor([qmax], dtype=torch.float32).to(max_val.device)
    
    zero_point.round_()

    return scale, zero_point

def quantize_tensor(x, scale, zero_point, num_bits=9, signed=False):
    if signed:
        qmin = - 2. ** (num_bits - 1)
        qmax = 2. ** (num_bits - 1) - 1
    else:
        qmin = 0.
        qmax = 2. ** num_bits - 1.
 
    q_x = zero_point + x / scale
    q_x.clamp_(qmin, qmax).round_()
    
    return q_x
 
def dequantize_tensor(q_x, scale, zero_point):
    return scale * (q_x - zero_point)


def search(M):
    P = 7000
    n = 1
    while True:
        Mo = int(round(2 ** n * M))
        # Mo 
        approx_result = Mo * P >> n
        result = int(round(M * P))
        error = approx_result - result

        print("n=%d, Mo=%f, approx=%d, result=%d, error=%f" % \
            (n, Mo, approx_result, result, error))

        if math.fabs(error) < 1e-9 or n >= 22:
            return Mo, n
        n += 1

        

def add_error_by_value(x, error_vector):
    if x.device != error_vector.device:
        error_vector = error_vector.to(x.device)

    boundaries = torch.arange(-31.5, 30.6, step=1.0, device=x.device, dtype=x.dtype)

    if error_vector.ndim == 2 and error_vector.shape[0] == 1:
        error_vector = error_vector.squeeze(0)

    if error_vector.ndim == 1:
        indices = torch.bucketize(x, boundaries, right=True)
        indices = torch.clamp(indices, 0, error_vector.numel() - 1)
        return x + error_vector[indices]

    #if error_vector.ndim == 2 and error_vector.shape[0] == x.shape[1]:
    if error_vector.ndim == 2 and error_vector.shape[0] >1:    
        out = x.clone()
        for c in range(x.shape[1]):
            channel_values = x[:, c, :, :]
            indices = torch.bucketize(channel_values, boundaries, right=True)
            indices = torch.clamp(indices, 0, error_vector.shape[1] - 1)
            out[:, c, :, :] = channel_values + error_vector[c, indices]
        return out

    raise ValueError(f"Unsupported error_vector shape {tuple(error_vector.shape)} for x shape {tuple(x.shape)}")

def add_error_by_value_act(x, error_vector):
    if x.device != error_vector.device:
        error_vector = error_vector.to(x.device)

    boundaries = torch.arange(0.5, 62.6, step=1.0, device=x.device, dtype=x.dtype)

    if error_vector.ndim == 2 and error_vector.shape[0] == 1:
        error_vector = error_vector.squeeze(0)

    if error_vector.ndim == 1:
        indices = torch.bucketize(x, boundaries, right=True)
        indices = torch.clamp(indices, 0, error_vector.numel() - 1)
        return x + error_vector[indices]

    #if error_vector.ndim == 2 and error_vector.shape[0] == x.shape[1]:
    if error_vector.ndim == 2 and error_vector.shape[0] >1:
        out = x.clone()
        for c in range(x.shape[1]):
            channel_values = x[:, c, :, :]
            indices = torch.bucketize(channel_values, boundaries, right=True)
            indices = torch.clamp(indices, 0, error_vector.shape[1] - 1)
            out[:, c, :, :] = channel_values + error_vector[c, indices]
        return out

    raise ValueError(f"Unsupported error_vector shape {tuple(error_vector.shape)} for x shape {tuple(x.shape)}")

    


class QParam(nn.Module):

    def __init__(self, num_bits=9):
        super(QParam, self).__init__()
        self.num_bits = num_bits
        #scale = torch.tensor([], requires_grad=False)
        scale = torch.tensor(0.0, requires_grad=False)
        zero_point = torch.tensor(0.0, requires_grad=False)
        min = torch.tensor(0.0, requires_grad=False)
        max = torch.tensor(0.0, requires_grad=False)
        self.register_buffer('scale', scale)
        self.register_buffer('zero_point', zero_point)
        self.register_buffer('min', min)
        self.register_buffer('max', max)

    def update(self, tensor):
        flat = tensor.detach().reshape(-1)

        max_samples = 16000000
        if flat.numel() > max_samples:
            step = (flat.numel() + max_samples - 1) // max_samples
            flat = flat[::step]

        p5 = torch.quantile(flat, 0.00008)  # 5th percentile for lower bound
        p95 = torch.quantile(flat, 0.99992)  # 95th percentile for upper bound
    
        #if self.max.nelement() == 0 or self.max.data < tensor.max().data:
        #    self.max.data = tensor.max().data
        if self.max.nelement() == 0 or self.max.data < p95:
            self.max.data = p95
        self.max.clamp_(min=0)
        
        #if self.min.nelement() == 0 or self.min.data > tensor.min().data:
        #    self.min.data = tensor.min().data
        if self.min.nelement() == 0 or self.min.data > p5:
            self.min.data = p5
        self.min.clamp_(max=0)
        
        self.scale, self.zero_point = calcScaleZeroPoint(self.min, self.max, self.num_bits)
    
    def quantize_tensor(self, tensor):
        return quantize_tensor(tensor, self.scale, self.zero_point, num_bits=self.num_bits)

    def dequantize_tensor(self, q_x):
        return dequantize_tensor(q_x, self.scale, self.zero_point)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        key_names = ['scale', 'zero_point', 'min', 'max']
        for key in key_names:
            value = getattr(self, key)
            value.data = state_dict[prefix + key].data
            state_dict.pop(prefix + key)

    def __str__(self):
        info = 'scale: %.10f ' % self.scale
        info += 'zp: %d ' % self.zero_point
        info += 'min: %.6f ' % self.min
        info += 'max: %.6f' % self.max
        return info

class QParam_img(nn.Module):

    def __init__(self, num_bits=9):
        super(QParam_img, self).__init__()
        self.num_bits = num_bits
        #scale = torch.tensor([], requires_grad=False)
        scale = torch.tensor(0.0, requires_grad=False)
        zero_point = torch.tensor(0.0, requires_grad=False)
        min = torch.tensor(0.0, requires_grad=False)
        max = torch.tensor(0.0, requires_grad=False)
        self.register_buffer('scale', scale)
        self.register_buffer('zero_point', zero_point)
        self.register_buffer('min', min)
        self.register_buffer('max', max)

    def update(self, tensor):
        flat = tensor.flatten()
        #p5 = torch.quantile(flat, 0.0001)  # 5th percentile for lower bound; for cifar10
        #p95 = torch.quantile(flat, 0.9999)  # 95th percentile for upper bound  for cifar10
        p5 = torch.quantile(flat, 0.01)  # 5th percentile for lower bound; for cifar10
        p95 = torch.quantile(flat, 0.99)  # 95th percentile for upper bound  for cifar10
        #if self.max.nelement() == 0 or self.max.data < tensor.max().data:
        #    self.max.data = tensor.max().data
        if self.max.nelement() == 0 or self.max.data < p95:
            self.max.data = p95
        self.max.clamp_(min=0)
        
        #if self.min.nelement() == 0 or self.min.data > tensor.min().data:
        #    self.min.data = tensor.min().data
        if self.min.nelement() == 0 or self.min.data > p5:
            self.min.data = p5
        self.min.clamp_(max=0)
        
        self.scale, self.zero_point = calcScaleZeroPoint(self.min, self.max, self.num_bits)
    
    def quantize_tensor(self, tensor):
        return quantize_tensor(tensor, self.scale, self.zero_point, num_bits=self.num_bits)

    def dequantize_tensor(self, q_x):
        return dequantize_tensor(q_x, self.scale, self.zero_point)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        key_names = ['scale', 'zero_point', 'min', 'max']
        for key in key_names:
            value = getattr(self, key)
            value.data = state_dict[prefix + key].data
            state_dict.pop(prefix + key)

    def __str__(self):
        info = 'scale: %.10f ' % self.scale
        info += 'zp: %d ' % self.zero_point
        info += 'min: %.6f ' % self.min
        info += 'max: %.6f' % self.max
        return info
    
class QParam_W(nn.Module):

    def __init__(self, num_bits=9):
        super(QParam_W, self).__init__()
        self.num_bits = num_bits
        self.zero_point = 2**(num_bits - 1)
        #scale = torch.tensor([], requires_grad=False)
        scale = torch.tensor(0.0, requires_grad=False)
        #zero_point = torch.tensor(0.0, requires_grad=False)
        min = torch.tensor(0.0, requires_grad=False)
        max = torch.tensor(0.0, requires_grad=False)
        self.register_buffer('scale', scale)
        #self.register_buffer('zero_point', zero_point)
        self.register_buffer('min', min)
        self.register_buffer('max', max)

    def update(self, tensor):
        flat = tensor.flatten()
        p5 = torch.quantile(flat, 0.001)  # 5th percentile for lower bound
        p95 = torch.quantile(flat, 0.999)  # 95th percentile for upper bound
    
        #if self.max.nelement() == 0 or self.max.data < tensor.max().data:
        #    self.max.data = tensor.max().data
        if self.max.nelement() == 0 or self.max.data < p95:
            self.max.data = p95
        self.max.clamp_(min=0)
        
        #if self.min.nelement() == 0 or self.min.data > tensor.min().data:
        #    self.min.data = tensor.min().data
        if self.min.nelement() == 0 or self.min.data > p5:
            self.min.data = p5
        self.min.clamp_(max=0)
        
        #self.scale, self.zero_point = calcScaleZeroPoint(self.min, self.max, self.num_bits)
        self.scale, _= calcScaleZeroPoint(self.min, self.max, self.num_bits)
    
    def quantize_tensor(self, tensor):
        return quantize_tensor(tensor, self.scale, self.zero_point, num_bits=self.num_bits)

    def dequantize_tensor(self, q_x):
        return dequantize_tensor(q_x, self.scale, self.zero_point)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        #key_names = ['scale', 'zero_point', 'min', 'max']
        key_names = ['scale', 'min', 'max']
        for key in key_names:
            value = getattr(self, key)
            value.data = state_dict[prefix + key].data
            state_dict.pop(prefix + key)

    def __str__(self):
        info = 'scale: %.10f ' % self.scale
        info += 'zp: %d ' % self.zero_point
        info += 'min: %.6f ' % self.min
        info += 'max: %.6f' % self.max
        return info

class QParam_W_conv2(nn.Module):

    def __init__(self, num_bits=9):
        super(QParam_W_conv2, self).__init__()
        self.num_bits = num_bits
        self.zero_point = 2**(num_bits - 1)
        #scale = torch.tensor([], requires_grad=False)
        scale = torch.tensor(0.0, requires_grad=False)
        #zero_point = torch.tensor(0.0, requires_grad=False)
        min = torch.tensor(0.0, requires_grad=False)
        max = torch.tensor(0.0, requires_grad=False)
        self.register_buffer('scale', scale)
        #self.register_buffer('zero_point', zero_point)
        self.register_buffer('min', min)
        self.register_buffer('max', max)

    def update(self, tensor):
        flat = tensor.flatten()
        p5 = torch.quantile(flat, 0.1)  # 5th percentile for lower bound
        p95 = torch.quantile(flat, 0.95)  # 95th percentile for upper bound
    
        #if self.max.nelement() == 0 or self.max.data < tensor.max().data:
        #    self.max.data = tensor.max().data
        if self.max.nelement() == 0 or self.max.data < p95:
            self.max.data = p95
        self.max.clamp_(min=0)
        
        #if self.min.nelement() == 0 or self.min.data > tensor.min().data:
        #    self.min.data = tensor.min().data
        if self.min.nelement() == 0 or self.min.data > p5:
            self.min.data = p5
        self.min.clamp_(max=0)
        
        #self.scale, self.zero_point = calcScaleZeroPoint(self.min, self.max, self.num_bits)
        self.scale, _= calcScaleZeroPoint(self.min, self.max, self.num_bits)
    
    def quantize_tensor(self, tensor):
        return quantize_tensor(tensor, self.scale, self.zero_point, num_bits=self.num_bits)

    def dequantize_tensor(self, q_x):
        return dequantize_tensor(q_x, self.scale, self.zero_point)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        #key_names = ['scale', 'zero_point', 'min', 'max']
        key_names = ['scale', 'min', 'max']
        for key in key_names:
            value = getattr(self, key)
            value.data = state_dict[prefix + key].data
            state_dict.pop(prefix + key)

    def __str__(self):
        info = 'scale: %.10f ' % self.scale
        info += 'zp: %d ' % self.zero_point
        info += 'min: %.6f ' % self.min
        info += 'max: %.6f' % self.max
        return info

class QParam_W_conv1(nn.Module):

    def __init__(self, num_bits=9):
        super(QParam_W_conv1, self).__init__()
        self.num_bits = num_bits
        self.zero_point = 2**(num_bits - 1)
        #scale = torch.tensor([], requires_grad=False)
        scale = torch.tensor(0.0, requires_grad=False)
        #zero_point = torch.tensor(0.0, requires_grad=False)
        min = torch.tensor(0.0, requires_grad=False)
        max = torch.tensor(0.0, requires_grad=False)
        self.register_buffer('scale', scale)
        #self.register_buffer('zero_point', zero_point)
        self.register_buffer('min', min)
        self.register_buffer('max', max)

    def update(self, tensor):
        flat = tensor.flatten()
        p5 = torch.quantile(flat, 0.0001)  # 5th percentile for lower bound
        p95 = torch.quantile(flat, 0.9999)  # 95th percentile for upper bound
    
        #if self.max.nelement() == 0 or self.max.data < tensor.max().data:
        #    self.max.data = tensor.max().data
        if self.max.nelement() == 0 or self.max.data < p95:
            self.max.data = p95
        self.max.clamp_(min=0)
        
        #if self.min.nelement() == 0 or self.min.data > tensor.min().data:
        #    self.min.data = tensor.min().data
        if self.min.nelement() == 0 or self.min.data > p5:
            self.min.data = p5
        self.min.clamp_(max=0)
        
        #self.scale, self.zero_point = calcScaleZeroPoint(self.min, self.max, self.num_bits)
        self.scale, _= calcScaleZeroPoint(self.min, self.max, self.num_bits)
    
    def quantize_tensor(self, tensor):
        return quantize_tensor(tensor, self.scale, self.zero_point, num_bits=self.num_bits)

    def dequantize_tensor(self, q_x):
        return dequantize_tensor(q_x, self.scale, self.zero_point)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        #key_names = ['scale', 'zero_point', 'min', 'max']
        key_names = ['scale', 'min', 'max']
        for key in key_names:
            value = getattr(self, key)
            value.data = state_dict[prefix + key].data
            state_dict.pop(prefix + key)

    def __str__(self):
        info = 'scale: %.10f ' % self.scale
        info += 'zp: %d ' % self.zero_point
        info += 'min: %.6f ' % self.min
        info += 'max: %.6f' % self.max
        return info




class QModule(nn.Module):

    def __init__(self, qi=True, qo=True, num_bits=9):
        super(QModule, self).__init__()
        if qi:
            self.qi = QParam(num_bits=num_bits)
        if qo:
            self.qo = QParam(num_bits=num_bits)

    def freeze(self):
        pass

    def quantize_inference(self, x):
        raise NotImplementedError('quantize_inference should be implemented.')
    
class QModule_in(nn.Module):

    def __init__(self, qi=True, qo=True, num_bits=9, img_num_bits=9):
        super(QModule_in, self).__init__()
        if qi:
            self.qi = QParam_img(num_bits=img_num_bits)
        if qo:
            self.qo = QParam(num_bits=num_bits)

    def freeze(self):
        pass

    def quantize_inference(self, x):
        raise NotImplementedError('quantize_inference should be implemented.')
    
class QModule2(nn.Module):

    def __init__(self, qi1=False, qi2=False, qo=True, num_bits=9):
        super(QModule2, self).__init__()
        if qi1:
            self.qi1 = QParam(num_bits=num_bits)
        if qi2:
            self.qi2 = QParam(num_bits=num_bits)
        if qo:
            self.qo = QParam(num_bits=num_bits)

    def freeze(self):
        pass

    def quantize_inference(self, x):
        raise NotImplementedError('quantize_inference should be implemented.')

class QAdd(QModule2):

    def __init__(self, qi1=False, qi2=False, qo=True, num_bits=9):
        super(QAdd, self).__init__(qi1=qi1, qi2=qi2, qo=qo, num_bits=num_bits)
        self.num_bits = num_bits
        """""self.act_scale = act_scale
        self.act_zero_point = act_zero_point"""
        #self.register_buffer('M', torch.tensor([], requires_grad=False))  # 将M注册为buffer
        self.register_buffer('M', torch.tensor(0.0, requires_grad=False))
        self.register_buffer('Min2', torch.tensor(0.0, requires_grad=False))  # 将M注册为buffer

    def freeze(self, qi1=None, qi2=None, qo=None):
        
        #if hasattr(self, 'qi1') and qi1 is not None:
        #    raise ValueError('qi1 has been provided in init function.')
        if not hasattr(self, 'qi1') and qi1 is None:
            raise ValueError('qi1 is not existed, should be provided.')
        
        #if hasattr(self, 'qi2') and qi2 is not None:
        #    raise ValueError('qi2 has been provided in init function.')
        if not hasattr(self, 'qi2') and qi2 is None:
            raise ValueError('qi2 is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi1 is not None:
            self.qi1 = qi1
        if qi2 is not None:
            self.qi2 = qi2
        if qo is not None:
            self.qo = qo
        

        
        self.M.data = ( self.qi1.scale / self.qo.scale).data
        self.Min2.data = ( self.qi2.scale / self.qi1.scale).data


    def forward(self, x1, x2):
        if hasattr(self, 'qi1'):
            self.qi1.update(x1)
            x1 = FakeQuantize.apply(x1, self.qi1)

        if hasattr(self, 'qi2'):
            self.qi2.update(x2)
            x2 = FakeQuantize.apply(x2, self.qi2)


        x = x1 + x2

        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x
    
    def fixed_forward(self, x1, x2):
        if hasattr(self, 'qi1'):
            #self.qi1.update(x1)
            x1 = FakeQuantize.apply(x1, self.qi1)

        if hasattr(self, 'qi2'):
            #self.qi2.update(x2)
            x2 = FakeQuantize.apply(x2, self.qi2)


        x = x1 + x2

        if hasattr(self, 'qo'):
            #self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x

    def quantize_inference(self, x1, x2):
        x1 = x1 - self.qi1.zero_point
        x2 = x2 - self.qi2.zero_point
        #x2 = self.Min2 * x2
        x2 = 1 * x2
        x = x1 + x2 
        #x = self.M * x
        x = 1 * x
        print("Madd:", self.M.item())
        print("Min2:", self.Min2.item())
        x.round_() 
        x = x + self.qo.zero_point        
        x.clamp_(0., 2.**self.num_bits-1.).round_()
        return x
    

class QConv2d(QModule):

    def __init__(self, conv_module, qi=True, qo=True, num_bits=9):
        super(QConv2d, self).__init__(qi=qi, qo=qo, num_bits=num_bits)
        self.num_bits = num_bits
        """self.w_scale = w_scale
        self.w_zero_point = w_zero_point
        self.act_scale = act_scale
        self.act_zero_point = act_zero_point"""
        self.conv_module = conv_module
        self.qw = QParam(num_bits=num_bits)
        self.register_buffer('M', torch.tensor([], requires_grad=False))  # 将M注册为buffer

    def freeze(self, qi=None, qo=None, w_scale=1, w_zero_point=0, act_scale=1, act_zero_point=0):
        
        if hasattr(self, 'qi') and qi is not None:
            raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi is not None:
            self.qi = qi
        if qo is not None:
            self.qo = qo
        
        self.qi.scale = act_scale
        self.qi.zero_point = act_zero_point
        self.qo.scale = act_scale
        self.qo.zero_point = act_zero_point
        self.qw.scale = w_scale
        self.qw.zero_point = w_zero_point
        
        self.M.data = (self.qw.scale * self.qi.scale / self.qo.scale).data

        #self.conv_module.weight.data = self.qw.quantize_tensor(self.conv_module.weight.data, signed=True)
        self.conv_module.weight.data = quantize_tensor(self.conv_module.weight.data, scale=self.qw.scale, zero_point=self.qw.zero_point, signed=True)
        self.conv_module.weight.data = self.conv_module.weight.data - self.qw.zero_point

        self.conv_module.bias.data = quantize_tensor(self.conv_module.bias.data, scale=self.qi.scale * self.qw.scale,
                                                     zero_point=0, num_bits=32, signed=True)

    def forward(self, x):
        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        self.qw.update(self.conv_module.weight.data)

        x = F.conv2d(x, FakeQuantize.apply(self.conv_module.weight, self.qw), self.conv_module.bias, 
                     stride=self.conv_module.stride,
                     padding=self.conv_module.padding, dilation=self.conv_module.dilation, 
                     groups=self.conv_module.groups)

        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x

    def quantize_inference(self, x):
        x = x - self.qi.zero_point
        x = self.conv_module(x)
        x = self.M * x
        x.round_() 
        x = x + self.qo.zero_point        
        x.clamp_(0., 2.**self.num_bits-1.).round_()
        return x


class QLinear(QModule):

    def __init__(self, fc_module, qi=False, qo=True, num_bits=9, act_num_bits=9):
        super(QLinear, self).__init__(qi=qi, qo=qo, num_bits=act_num_bits)
        self.num_bits = num_bits
        self.act_num_bits = act_num_bits
        """self.w_scale = w_scale
        self.w_zero_point = w_zero_point
        self.act_scale = act_scale
        self.act_zero_point = act_zero_point"""
        self.fc_module = fc_module
        self.qw = QParam(num_bits=num_bits)
        self.qb = QParam(num_bits=num_bits)
        self.register_buffer('M', torch.tensor(0.0, requires_grad=False))  # 将M注册为buffer

    def freeze(self, qi=None, qo=None):

        #if hasattr(self, 'qi') and qi is not None:
        #    raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi is not None:
            self.qi = qi
        if qo is not None:
            self.qo = qo
        
        
        self.M.data = (self.qw.scale * self.qi.scale / self.qo.scale).data

        print('fc bias:')
        print(self.fc_module.bias.data)

        #self.fc_module.weight.data = self.qw.quantize_tensor(self.fc_module.weight.data, signed=True)
        self.fc_module.weight.data = quantize_tensor(self.fc_module.weight.data, scale=self.qw.scale, zero_point=self.qw.zero_point, num_bits=self.num_bits, signed=False)
        
        vals = self.fc_module.weight.data.flatten()
        if vals.is_floating_point():
            vals = vals.round()
        vals = vals.to(torch.int64)
        counts = torch.bincount(vals, minlength=64)  # length-64 histogram

        print("qw of linear histogram 0..63:", counts.tolist())
        print("qw_zero of linear :", self.qw.zero_point)

        self.fc_module.weight.data = self.fc_module.weight.data - self.qw.zero_point
        #self.fc_module.bias.data = quantize_tensor(self.fc_module.bias.data, scale=self.qi.scale * self.qw.scale,
        #self.fc_module.bias.data = quantize_tensor(self.fc_module.bias.data, scale=1,
        #                                           zero_point=0, num_bits=self.num_bits, signed=True)
        self.fc_module.bias.data = quantize_tensor(self.fc_module.bias.data, scale=self.qb.scale,
                                                     zero_point=self.qb.zero_point, num_bits=self.num_bits, signed=False)
        #                                             zero_point=0, num_bits=6, signed=True)
        self.fc_module.bias.data = self.fc_module.bias.data - self.qb.zero_point
        #self.fc_module.bias.data = (self.fc_module.bias.data * self.qb.scale / (self.qw.scale * self.qi.scale)).round_() # May not need round at this step

        
        print('qbias:')
        print(self.fc_module.bias.data)


    def forward(self, x):
        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        self.qw.update(self.fc_module.weight.data)
        self.qb.update(self.fc_module.bias.data)

        x = F.linear(x, FakeQuantize.apply(self.fc_module.weight, self.qw), FakeQuantize.apply(self.fc_module.bias, self.qb), )

        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x
    
    def fixed_forward(self, x):
        if hasattr(self, 'qi'):
            #self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        #self.qw.update(self.fc_module.weight.data)
        #self.qb.update(self.fc_module.bias.data)

        x = F.linear(x, FakeQuantize.apply(self.fc_module.weight, self.qw), FakeQuantize.apply(self.fc_module.bias, self.qb), )

        if hasattr(self, 'qo'):
            #self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x

    def quantize_inference(self, x, AMEM_error_vector=None, AACIM_error_vector=None):
        x = x - self.qi.zero_point
        #x = 0.5* x  # simulate output scaling in hardware
        bias = 1*self.fc_module.bias
        weight = self.fc_module.weight

        print("linear bias", bias)
        print("linear weight", weight)
        print("bias scale", (self.qb.scale / (self.qw.scale * self.qi.scale)))
        #bias= bias*(self.qb.scale / (self.qw.scale * self.qi.scale))
        #x = self.fc_module(x)
        x = F.linear(x, self.fc_module.weight, bias)
        print("out", x[0,:])
        #if error_vector is not None:
        #    x = x + error_vector[0:10].view(1, -1) # add IMC hardware error
        #x = self.M * x
        x = x/(256*2)
        print("M_linear:", (self.M.item()))
        print("out*M", x[0,:])
        x.round_() 
        x = x + self.qo.zero_point
        x.clamp_(0., 2.**self.act_num_bits-1.).round_()
        return x


class QReLU(QModule):

    def __init__(self, qi=False, num_bits=9):
        super(QReLU, self).__init__(qi=qi, num_bits=num_bits)

    def freeze(self, qi=None):
        
        if hasattr(self, 'qi') and qi is not None:
            raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if qi is not None:
            self.qi = qi

    def forward(self, x):
        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        x = F.relu(x)

        return x
    
    def quantize_inference(self, x):
        x = x.clone()
        x[x < self.qi.zero_point] = self.qi.zero_point
        return x

class QMaxPooling2d(QModule):

    def __init__(self, kernel_size=3, stride=1, padding=0, qi=False, num_bits=9):
        super(QMaxPooling2d, self).__init__(qi=qi, num_bits=num_bits)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def freeze(self, qi=None):
        #if hasattr(self, 'qi') and qi is not None:
        #    raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')
        if qi is not None:
            self.qi = qi

    def forward(self, x):
        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        x = F.max_pool2d(x, self.kernel_size, self.stride, self.padding)

        return x

    def quantize_inference(self, x):
        return F.max_pool2d(x, self.kernel_size, self.stride, self.padding)
    
class QAvgPooling2d(QModule):

    def __init__(self, kernel_size=2, stride=2, padding=0, qi=False, num_bits=9):
        super(QAvgPooling2d, self).__init__(qi=qi, num_bits=num_bits)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def freeze(self, qi=None):
        if hasattr(self, 'qi') and qi is not None:
            raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')
        if qi is not None:
            self.qi = qi

    def forward(self, x):
        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        x = F.avg_pool2d(x, self.kernel_size, self.stride, self.padding)

        return x

    def quantize_inference(self, x):
        return F.avg_pool2d(x, self.kernel_size, self.stride, self.padding)


class QConvBN(QModule):

    def __init__(self, conv_module, bn_module, qi=True, qo=True, num_bits=9):
        super(QConvBN, self).__init__(qi=qi, qo=qo, num_bits=num_bits)
        self.num_bits = num_bits
        """self.w_scale = w_scale
        self.w_zero_point = w_zero_point
        self.act_scale = act_scale
        self.act_zero_point = act_zero_point"""
        self.conv_module = conv_module
        self.bn_module = bn_module
        self.qw = QParam(num_bits=num_bits)
        self.qb = QParam(num_bits=32)
        self.register_buffer('M', torch.tensor([], requires_grad=False))  # 将M注册为buffer

    def fold_bn(self, mean, std):
        if self.bn_module.affine:
            gamma_ = self.bn_module.weight / std
            weight = self.conv_module.weight * gamma_.view(self.conv_module.out_channels, 1, 1, 1)
            if self.conv_module.bias is not None:
                bias = gamma_ * self.conv_module.bias - gamma_ * mean + self.bn_module.bias
            else:
                bias = self.bn_module.bias - gamma_ * mean
        else:
            gamma_ = 1 / std
            weight = self.conv_module.weight * gamma_
            if self.conv_module.bias is not None:
                bias = gamma_ * self.conv_module.bias - gamma_ * mean
            else:
                bias = -gamma_ * mean
            
        return weight, bias


    def forward(self, x):

        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        if self.training:
            y = F.conv2d(x, self.conv_module.weight, self.conv_module.bias, 
                            stride=self.conv_module.stride,
                            padding=self.conv_module.padding,
                            dilation=self.conv_module.dilation,
                            groups=self.conv_module.groups)
            y = y.permute(1, 0, 2, 3) # NCHW -> CNHW
            y = y.contiguous().view(self.conv_module.out_channels, -1) # CNHW -> C,NHW
            # mean = y.mean(1)
            # var = y.var(1)
            mean = y.mean(1).detach()
            var = y.var(1).detach()
            self.bn_module.running_mean = \
                (1 - self.bn_module.momentum) * self.bn_module.running_mean + \
                self.bn_module.momentum * mean
            self.bn_module.running_var = \
                (1 - self.bn_module.momentum) * self.bn_module.running_var + \
                self.bn_module.momentum * var
        else:
            mean = Variable(self.bn_module.running_mean)
            var = Variable(self.bn_module.running_var)

        std = torch.sqrt(var + self.bn_module.eps)

        weight, bias = self.fold_bn(mean, std)

        self.qw.update(weight.data)

        x = F.conv2d(x, FakeQuantize.apply(weight, self.qw), bias, 
                stride=self.conv_module.stride,
                padding=self.conv_module.padding, dilation=self.conv_module.dilation, 
                groups=self.conv_module.groups)


        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x

    def freeze(self, qi=None, qo=None, w_scale=1, w_zero_point=0, act_scale=1, act_zero_point=0):
        if hasattr(self, 'qi') and qi is not None:
            raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi is not None:
            self.qi = qi
        if qo is not None:
            self.qo = qo

        self.qi.scale = act_scale
        self.qi.zero_point = act_zero_point
        self.qo.scale = act_scale
        self.qo.zero_point = act_zero_point
        self.qw.scale = w_scale
        self.qw.zero_point = w_zero_point


        self.M.data = (self.qw.scale * self.qi.scale / self.qo.scale).data

        std = torch.sqrt(self.bn_module.running_var + self.bn_module.eps)

        weight, bias = self.fold_bn(self.bn_module.running_mean, std)
        #self.conv_module.weight.data = self.qw.quantize_tensor(weight.data, signed=True)
        self.conv_module.weight.data = quantize_tensor(weight.data, scale=self.qw.scale, zero_point=self.qw.zero_point, signed=True)
        self.conv_module.weight.data = self.conv_module.weight.data - self.qw.zero_point

        self.conv_module.bias.data = quantize_tensor(bias, scale=self.qi.scale * self.qw.scale,
                                                     zero_point=0, num_bits=self.num_bits, signed=True)

    def quantize_inference(self, x):
        x = x - self.qi.zero_point
        x = self.conv_module(x)
        x = self.M * x
        x.round_() 
        x = x + self.qo.zero_point        
        x.clamp_(0., 2.**self.num_bits-1.).round_()
        return x
        
class QConvBNReLU(QModule):

    def __init__(self, conv_module, bn_module, qi=False, qo=True, num_bits=9, act_num_bits=9):
        super(QConvBNReLU, self).__init__(qi=qi, qo=qo, num_bits=act_num_bits)
        self.num_bits = num_bits
        self.act_num_bits = act_num_bits
        """self.w_scale = w_scale
        self.w_zero_point = w_zero_point
        self.act_scale = act_scale
        self.act_zero_point = act_zero_point"""
        self.conv_module = conv_module
        self.indvidual_bias = conv_module.bias
        self.bn_module = bn_module
        self.qw = QParam_W(num_bits=num_bits)
        self.qb = QParam_W(num_bits=num_bits)
        self.register_buffer('M', torch.tensor(0.0, requires_grad=False))  # 将M注册为buffer

    def fold_bn(self, mean, std):
        if self.bn_module.affine:
            gamma_ = self.bn_module.weight / std
            weight = self.conv_module.weight * gamma_.view(self.conv_module.out_channels, 1, 1, 1)
            if self.conv_module.bias is not None:
                bias = gamma_ * self.conv_module.bias - gamma_ * mean + self.bn_module.bias
            else:
                bias = self.bn_module.bias - gamma_ * mean
        else:
            gamma_ = 1 / std
            weight = self.conv_module.weight * gamma_
            if self.conv_module.bias is not None:
                bias = gamma_ * self.conv_module.bias - gamma_ * mean
            else:
                bias = -gamma_ * mean
            
        return weight, bias


    def forward(self, x):

        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        if self.training:
            y = F.conv2d(x, self.conv_module.weight, self.conv_module.bias, 
                            stride=self.conv_module.stride,
                            padding=self.conv_module.padding,
                            dilation=self.conv_module.dilation,
                            groups=self.conv_module.groups)
            y = y.permute(1, 0, 2, 3) # NCHW -> CNHW
            y = y.contiguous().view(self.conv_module.out_channels, -1) # CNHW -> C,NHW
            # mean = y.mean(1)
            # var = y.var(1)
            mean = y.mean(1).detach()
            var = y.var(1).detach()
            self.bn_module.running_mean = \
                (1 - self.bn_module.momentum) * self.bn_module.running_mean + \
                self.bn_module.momentum * mean
            self.bn_module.running_var = \
                (1 - self.bn_module.momentum) * self.bn_module.running_var + \
                self.bn_module.momentum * var
        else:
            mean = Variable(self.bn_module.running_mean)
            var = Variable(self.bn_module.running_var)

        std = torch.sqrt(var + self.bn_module.eps)

        weight, bias = self.fold_bn(mean, std)

        self.qw.update(weight.data)
        self.qb.update(bias.data)

        #print("other qi_bits:", self.qi.num_bits, "qw_bits:", self.qw.num_bits, "qb_bits:", self.qb.num_bits, "qo_bits:", self.qo.num_bits)

        x = F.conv2d(x, FakeQuantize.apply(weight, self.qw), FakeQuantize.apply(bias, self.qb), 
                stride=self.conv_module.stride,
                padding=self.conv_module.padding, dilation=self.conv_module.dilation, 
                groups=self.conv_module.groups)
        
        #partial = None
        #for i in range(int((weight.shape[2]*weight.shape[3]/2))):
        #    error_vector = torch.randn(128, device=x.device, dtype=torch.float32) * (512/3)
        #    partial = error_vector if partial is None else partial + error_vector # add random IMC hardware error
        #partial = self.qw.scale * self.qi.scale * partial
        #x = x + partial.view(1, -1, 1, 1)

        #error_vector = torch.randn_like(x) * (512/3) 
        #x = x + self.qw.scale * self.qi.scale * error_vector # add random IMC hardware error
        #print("max error added to conv output: ", (self.qw.scale * self.qi.scale * error_vector).abs().max().item())

        x = F.relu(x)

        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x

    def fixed_forward(self, x):

        if hasattr(self, 'qi'):
            #self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        if self.training:
            y = F.conv2d(x, self.conv_module.weight, self.conv_module.bias, 
                            stride=self.conv_module.stride,
                            padding=self.conv_module.padding,
                            dilation=self.conv_module.dilation,
                            groups=self.conv_module.groups)
            y = y.permute(1, 0, 2, 3) # NCHW -> CNHW
            y = y.contiguous().view(self.conv_module.out_channels, -1) # CNHW -> C,NHW
            # mean = y.mean(1)
            # var = y.var(1)
            mean = y.mean(1).detach()
            var = y.var(1).detach()
            self.bn_module.running_mean = \
                (1 - self.bn_module.momentum) * self.bn_module.running_mean + \
                self.bn_module.momentum * mean
            self.bn_module.running_var = \
                (1 - self.bn_module.momentum) * self.bn_module.running_var + \
                self.bn_module.momentum * var
        else:
            mean = Variable(self.bn_module.running_mean)
            var = Variable(self.bn_module.running_var)

        std = torch.sqrt(var + self.bn_module.eps)

        weight, bias = self.fold_bn(mean, std)

        #self.qw.update(weight.data)
        #self.qb.update(bias.data)

        x = F.conv2d(x, FakeQuantize.apply(weight, self.qw), FakeQuantize.apply(bias, self.qb), 
                stride=self.conv_module.stride,
                padding=self.conv_module.padding, dilation=self.conv_module.dilation, 
                groups=self.conv_module.groups)

        x = F.relu(x)

        if hasattr(self, 'qo'):
            #self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x

    
    def freeze(self, qi=None, qo=None):
        #if hasattr(self, 'qi') and qi is not None:
        #    raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi is not None:
            self.qi = qi
        if qo is not None:
            self.qo = qo



        self.M.data = (self.qw.scale * self.qi.scale / self.qo.scale).data

        #std = torch.sqrt(self.bn_module.running_var + self.bn_module.eps)
        std = torch.sqrt(self.bn_module.running_var)
        weight, bias = self.fold_bn(self.bn_module.running_mean, std)
    
        
        #self.qb.max = bias.max().data
        #self.qb.min = bias.min().data
        #self.qb.scale, self.qb.zero_point = calcScaleZeroPoint(self.qb.min, self.qb.max, self.num_bits)
        
        #print('bias:')
        #print(bias)
        #print('\nbias_max= {:.4f} bias_min= {:.4f} bias_scale= {:.4f} bias_zero_point= {:.4f}'.format(self.qb.max, self.qb.min, self.qb.scale, self.qb.zero_point))
        #self.conv_module.weight.data = self.qw.quantize_tensor(weight.data, signed=True)
        self.conv_module.weight.data = quantize_tensor(weight.data, scale=self.qw.scale, zero_point=self.qw.zero_point, num_bits=self.num_bits, signed=False)

        vals = self.conv_module.weight.data.flatten()
        if vals.is_floating_point():
            vals = vals.round()
        vals = vals.to(torch.int64)
        counts = torch.bincount(vals, minlength=64)  # length-64 histogram

        print("qw of conv histogram 0..63:", counts.tolist())

        self.conv_module.weight.data = self.conv_module.weight.data - self.qw.zero_point

        #self.conv_module.bias.data = quantize_tensor(bias.data, scale=self.qi.scale * self.qw.scale,
        #                                             zero_point=0, num_bits=7, signed=True)
        
        self.conv_module.bias.data = quantize_tensor(bias.data, scale=self.qb.scale,
                                                     zero_point=self.qb.zero_point, num_bits=self.num_bits, signed=False)
        #                                             zero_point=0, num_bits=6, signed=True)
        vals = self.conv_module.bias.data.flatten()
        if vals.is_floating_point():
            vals = vals.round()
        vals = vals.to(torch.int64)
        counts = torch.bincount(vals, minlength=64)  # length-64 histogram

        print("qb of conv histogram 0..63:", counts.tolist())

        self.conv_module.bias.data = self.conv_module.bias.data - self.qb.zero_point
        #self.conv_module.bias.data = (self.conv_module.bias.data  / self.qi.scale).round_()
        # input(1) of bias need to be scale 1/qb.scale--ELWOOD 
        #self.conv_module.bias.data = (self.conv_module.bias.data * self.qb.scale / (self.qw.scale * self.qi.scale)).round_() # May not need round at this step

        
        #print('qbias:')
        #print(self.conv_module.bias.data)

    """def quantize_inference(self, x):
        x = x - self.qi.zero_point
        x = self.conv_module(x)
        x = self.M * x
        x.round_() 
        x = x + self.qo.zero_point    
        x.clamp_(0., 2.**self.act_num_bits-1.).round_()
        return x"""
    
    def quantize_inference(self, x, AMEM_error_vector=None, AACIM_error_vector=None, computing_layer=None):
        x = x - self.qi.zero_point
        vals = (self.conv_module.weight+self.qw.zero_point).data.flatten()
        #vals = (x).data.flatten()
        if vals.is_floating_point():
            vals = vals.round()
        vals = vals.to(torch.int64)
        counts = torch.bincount(vals, minlength=64)  # length-64 histogram

        #print("qw of conv histogram 0..63:", counts.tolist())
        #print(self.conv_module)
        #print("in", x[:,:,2,2])
        error_vector_in = torch.randn_like(x) * (1/3)
        #x = x + error_vector_in
        x = 1*x # simulate input boost in hardware
        x.clamp_(0., 90.)

        weight = self.conv_module.weight
        #weight=(0.25 * weight).round_()*4# round to 4 bit
        weight = 1*weight # simulate weight boost in hardware
        #weight.clamp_(-32., 31.)
        #print("w", weight[:,0,:,:])
        bias = self.conv_module.bias
        #bias=(0.25 * bias).round_()*4# round to 4 bit
        #bias.clamp_(-32., 31.)
        #print("bias", bias)
        #bias = 2*bias #  4 rows for bias
        

        
        '''match computing_layer:
            case 2:
                bias = 5*90*bias
                gain = 6.5
                #bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias
                print("conv2")
            case 3:
                bias = 8*139*bias #by two input driver for bias
                gain = 3
                #bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias
            case 4 | 5:
                bias = 5*90*bias #by down scale bais (7 to 6, -8 to -7)
                gain = 6.5
                #bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias
                print("conv4")
            case 6:
                bias = 8*90*bias
                gain = 4
                #bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias
            case 7:
                bias = 2*90*bias
                gain = 8.5
                #bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias
                print("conv7")
            case 8:
                bias = 3*90*bias
                gain = 6.5
                #bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias'''
    
        bias = 1*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias # simulate bias input boost in hardware
        #bias.clamp_(-32., 31.)
        print("bias scale", 1*(self.qb.scale / (self.qw.scale * self.qi.scale)))
        print("conv qw scale", self.qw.scale)
        print("conv qi scale", self.qi.scale)
        print("conv qo scale", self.qo.scale)
        kh, kw = weight.shape[2], weight.shape[3]

        imc_length = 256 # from 32,64,128,256,512

        reduction_length = weight.shape[1] * weight.shape[2] * weight.shape[3]
        num_chunks = (reduction_length + imc_length - 1) // imc_length
        flat_weight = weight.reshape(weight.shape[0], reduction_length)

        out = None
        for chunk_index in range(num_chunks):
            start_index = chunk_index * imc_length
            end_index = min(start_index + imc_length, reduction_length)

            chunk_weight = torch.zeros_like(flat_weight)
            chunk_weight[:, start_index:end_index] = flat_weight[:, start_index:end_index]
            chunk_weight = chunk_weight.reshape_as(weight)

            partial = F.conv2d(x, chunk_weight, None,
                               stride=self.conv_module.stride,
                               padding=self.conv_module.padding,
                               dilation=self.conv_module.dilation,
                               groups=self.conv_module.groups)
            if chunk_index == 0 and bias is not None:
                partial = partial + bias.view(1, -1, 1, 1)

            # Keep the hardware scale constant for a short final chunk.
            partial = partial / (2 * imc_length)
            if computing_layer > 1:
                partial = add_error_by_value(partial, AACIM_error_vector)

            out = partial if out is None else out + partial
            out = add_error_by_value_act(out, AMEM_error_vector)
            out = out.clamp_(-2.**(self.act_num_bits-1), 2.**(self.act_num_bits-1)-1.)#.round_() # amem refresh
            if chunk_index == 2:
                out = out.round_()
                    
             
        gain_error= 1+0.1*(random.randint(0,2)-1)# simulate gain buffer error

        #x = self.M * 256* 2* gain_error*out
        x = self.M * (2*imc_length)*out
        
     
        x = add_error_by_value_act(x, AMEM_error_vector)

        print("M:", (self.M.item()*(8*imc_length)))
        #x =out
        x.round_() 
        x = x + self.qo.zero_point    
        x.clamp_(0, 2.**self.act_num_bits-1.).round_()
        #print("out",x[0,:,2,2])
        #x = 2*x # boost to utilize full range
        return x

class QConvBNReLU_first(QModule_in):

    def __init__(self, conv_module, bn_module, qi=True, qo=True, num_bits=9, act_num_bits=9, img_num_bits=8):
        super(QConvBNReLU_first, self).__init__(qi=qi, qo=qo, num_bits=act_num_bits, img_num_bits=img_num_bits)
        self.num_bits = num_bits
        self.act_num_bits = act_num_bits
        """self.w_scale = w_scale
        self.w_zero_point = w_zero_point
        self.act_scale = act_scale
        self.act_zero_point = act_zero_point"""
        self.conv_module = conv_module
        self.indvidual_bias = conv_module.bias
        self.bn_module = bn_module
        self.qw = QParam_W_conv1(num_bits=6)
        self.qb = QParam_W_conv1(num_bits=6)
        self.register_buffer('M', torch.tensor(0.0, requires_grad=False))  # 将M注册为buffer
        #print("qi_bits:", self.qi.num_bits, "qw_bits:", self.qw.num_bits, "qb_bits:", self.qb.num_bits, "qo_bits:", self.qo.num_bits)

    def fold_bn(self, mean, std):
        if self.bn_module.affine:
            gamma_ = self.bn_module.weight / std
            weight = self.conv_module.weight * gamma_.view(self.conv_module.out_channels, 1, 1, 1)
            if self.conv_module.bias is not None:
                bias = gamma_ * self.conv_module.bias - gamma_ * mean + self.bn_module.bias
            else:
                bias = self.bn_module.bias - gamma_ * mean
        else:
            gamma_ = 1 / std
            weight = self.conv_module.weight * gamma_
            if self.conv_module.bias is not None:
                bias = gamma_ * self.conv_module.bias - gamma_ * mean
            else:
                bias = -gamma_ * mean
            
        return weight, bias


    def forward(self, x):

        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        if self.training:
            y = F.conv2d(x, self.conv_module.weight, self.conv_module.bias, 
                            stride=self.conv_module.stride,
                            padding=self.conv_module.padding,
                            dilation=self.conv_module.dilation,
                            groups=self.conv_module.groups)
            y = y.permute(1, 0, 2, 3) # NCHW -> CNHW
            y = y.contiguous().view(self.conv_module.out_channels, -1) # CNHW -> C,NHW
            # mean = y.mean(1)
            # var = y.var(1)
            mean = y.mean(1).detach()
            var = y.var(1).detach()
            self.bn_module.running_mean = \
                (1 - self.bn_module.momentum) * self.bn_module.running_mean + \
                self.bn_module.momentum * mean
            self.bn_module.running_var = \
                (1 - self.bn_module.momentum) * self.bn_module.running_var + \
                self.bn_module.momentum * var
        else:
            mean = Variable(self.bn_module.running_mean)
            var = Variable(self.bn_module.running_var)

        std = torch.sqrt(var + self.bn_module.eps)

        weight, bias = self.fold_bn(mean, std)

        self.qw.update(weight.data)
        self.qb.update(bias.data)

        #print("qi_bits:", self.qi.num_bits, "qw_bits:", self.qw.num_bits, "qb_bits:", self.qb.num_bits, "qo_bits:", self.qo.num_bits)

        x = F.conv2d(x, FakeQuantize.apply(weight, self.qw), FakeQuantize.apply(bias, self.qb), 
                stride=self.conv_module.stride,
                padding=self.conv_module.padding, dilation=self.conv_module.dilation, 
                groups=self.conv_module.groups)
        
        #partial = None
        #for i in range(int((weight.shape[1]*weight.shape[2]/2))):
        #    error_vector = torch.randn(128, device=x.device, dtype=torch.float32) * (64/3)
        #    partial = error_vector if partial is None else partial + error_vector # add random IMC hardware error
        #partial = self.qw.scale * self.qi.scale * partial
        #x = x + partial.view(1, -1, 1, 1)

        #error_vector = torch.randn_like(x) * (64/3) 
        #x = x + self.qw.scale * self.qi.scale * error_vector # add random IMC hardware error
        #print("max error added to conv1 output: ", (self.qw.scale * self.qi.scale * error_vector).abs().max().item())

        x = F.relu(x)

        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x
    
    def fixed_forward(self, x):

        if hasattr(self, 'qi'):
            #self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        if self.training:
            y = F.conv2d(x, self.conv_module.weight, self.conv_module.bias, 
                            stride=self.conv_module.stride,
                            padding=self.conv_module.padding,
                            dilation=self.conv_module.dilation,
                            groups=self.conv_module.groups)
            y = y.permute(1, 0, 2, 3) # NCHW -> CNHW
            y = y.contiguous().view(self.conv_module.out_channels, -1) # CNHW -> C,NHW
            # mean = y.mean(1)
            # var = y.var(1)
            mean = y.mean(1).detach()
            var = y.var(1).detach()
            self.bn_module.running_mean = \
                (1 - self.bn_module.momentum) * self.bn_module.running_mean + \
                self.bn_module.momentum * mean
            self.bn_module.running_var = \
                (1 - self.bn_module.momentum) * self.bn_module.running_var + \
                self.bn_module.momentum * var
        else:
            mean = Variable(self.bn_module.running_mean)
            var = Variable(self.bn_module.running_var)

        std = torch.sqrt(var + self.bn_module.eps)

        weight, bias = self.fold_bn(mean, std)

        #self.qw.update(weight.data)
        #self.qb.update(bias.data)

        x = F.conv2d(x, FakeQuantize.apply(weight, self.qw), FakeQuantize.apply(bias, self.qb), 
                stride=self.conv_module.stride,
                padding=self.conv_module.padding, dilation=self.conv_module.dilation, 
                groups=self.conv_module.groups)

        x = F.relu(x)

        if hasattr(self, 'qo'):
            #self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x
        

    def freeze(self, qi=None, qo=None):
        if hasattr(self, 'qi') and qi is not None:
            raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi is not None:
            self.qi = qi
        if qo is not None:
            self.qo = qo

        #print("qi_bits:", self.qi.num_bits, "qw_bits:", self.qw.num_bits, "qb_bits:", self.qb.num_bits, "qo_bits:", self.qo.num_bits)


        self.M.data = (self.qw.scale * self.qi.scale / self.qo.scale).data

        #std = torch.sqrt(self.bn_module.running_var + self.bn_module.eps)
        std = torch.sqrt(self.bn_module.running_var)
        weight, bias = self.fold_bn(self.bn_module.running_mean, std)
    
        
        #self.qb.max = bias.max().data
        #self.qb.min = bias.min().data
        #self.qb.scale, self.qb.zero_point = calcScaleZeroPoint(self.qb.min, self.qb.max, self.num_bits)
        
        #print('bias:')
        #print(bias)
        #print('\nbias_max= {:.4f} bias_min= {:.4f} bias_scale= {:.4f} bias_zero_point= {:.4f}'.format(self.qb.max, self.qb.min, self.qb.scale, self.qb.zero_point))
        #self.conv_module.weight.data = self.qw.quantize_tensor(weight.data, signed=True)
        self.conv_module.weight.data = quantize_tensor(weight.data, scale=self.qw.scale, zero_point=self.qw.zero_point, num_bits=self.qw.num_bits, signed=False)

        vals = self.conv_module.weight.data.flatten()
        if vals.is_floating_point():
            vals = vals.round()
        vals = vals.to(torch.int64)
        counts = torch.bincount(vals, minlength=64)  # length-64 histogram

        print("qw of conv1 histogram 0..63:", counts.tolist())
        print("qw_zero of conv1 :", self.qw.zero_point)

        self.conv_module.weight.data = self.conv_module.weight.data - self.qw.zero_point


        #self.conv_module.bias.data = quantize_tensor(bias.data, scale=self.qi.scale * self.qw.scale,
        #                                             zero_point=0, num_bits=7, signed=True)
        
        self.conv_module.bias.data = quantize_tensor(bias.data, scale=self.qb.scale,
                                                     zero_point=self.qb.zero_point, num_bits=self.qb.num_bits, signed=False)
        #                                             zero_point=0, num_bits=6, signed=True)
        self.conv_module.bias.data = self.conv_module.bias.data - self.qb.zero_point
        #self.conv_module.bias.data = (self.conv_module.bias.data  / self.qi.scale).round_()
        # input(1) of bias need to be scale 1/qb.scale--ELWOOD 
        #self.conv_module.bias.data = (self.conv_module.bias.data * self.qb.scale / (self.qw.scale * self.qi.scale)).round_() # May not need round at this step

        
        #print('qbias:')
        #print(self.conv_module.bias.data)

    def quantize_inference(self, x, AMEM_error_vector=None, AACIM_error_vector=None):
        x = x - self.qi.zero_point
        #pack_img_bytes(x)
        #print("in", x[0,:,:,:])
        x = 0.5*x # simulate input boost in hardware
        #x.clamp_(0., 115.)
        error_vector_in = torch.randn_like(x) * (1/3)
        #x = x + error_vector_in
        #print("in", x[:,:,3:7,3:7])
        weight = self.conv_module.weight
        #weight = weight # simulate weight boost in hardware
        #weight.clamp_(-32., 31.)
        #self.conv_module.weight.data = weight.data
        bias = self.conv_module.bias
        #print("conv1 bias", bias)

        bias = 0.5*(self.qb.scale / (self.qw.scale * self.qi.scale))*bias # simulate bias boost in hardware
        print("conv1 bias scale", 0.5*(self.qb.scale / (self.qw.scale * self.qi.scale)))
        print("conv1 qw scale", self.qw.scale)
        print("conv1 qi scale", self.qi.scale)
        print("conv1 qo scale", self.qo.scale)
        #self.conv_module.bias.data = bias.data
        #print("w", weight[:,0,:,:])
        #print("b", bias[:])
        #x = self.conv_module(x)
        kin = weight.shape[1]
        kh = weight.shape[2]
        #print("kin=", kin)

        #if error_vector is not None:
        #        partial = partial + error_vector.view(1, -1, 1, 1) # add IMC hardware error
        #partial.clamp_(-1984., 2048.) # clamp x to simulate overflow in chanrge pump based accumulation.
        
        
        #64 acc length
        partial = F.conv2d(x, weight, None,
                        stride=self.conv_module.stride,
                        padding=self.conv_module.padding,
                        dilation=self.conv_module.dilation,
                        groups=self.conv_module.groups)
        #print("psum", partial[:,:,1,1])
        if bias is not None:
            partial = partial + bias.view(1, -1, 1, 1)
            
        #random_indices = torch.randint(0, 3, (128,), dtype=torch.long, device=x.device)
        #error_vector = 128*(random_indices-1).float() # IMC after gain buffer has radom error in 3mV, 3mV means (64 because of sharing based computing x 4 gain/2).
        #error_vector = torch.randn(128, device=x.device, dtype=torch.float32) * (64/3) # 128 random
        #error_vector = torch.randn_like(partial) * (512/3)  # 128*16*16 random
        #print("error_vector", error_vector)
        
        #partial = partial + error_vector.view(1, -1, 1, 1) # add random IMC hardware error
        #partial = partial + error_vector # add random IMC hardware error
        #print("partial", partial)
        #error_vector_IMC = torch.randn_like(partial) * (384*1/3)
        #partial = partial+error_vector_IMC
        #x = (0.015625 * partial/8).round_() # conv1: acc length=64, 6bit C2C, 16x gain scale out due to the effect of reduced LSB error in chanrge sharing based accumulation.
        #x = (0.015625 * partial/8)
        x = (partial/(27*8)) # for original resent 3*3*3=27, modified 4*4*3=48
        #print("psum", x[0,:,2,2])
        x = add_error_by_value(x, AACIM_error_vector)
        #print("psum+error", x[0,:,2,2])
        #error_vector = torch.randn_like(partial) * (1/3)
        #print("error_vector", error_vector)
        #x = x+error_vector
        gain_error= 1+0.1*(random.randint(0,2)-1)# simulate gain buffer error
        #x = 1.25 *4 * x

        #x = self.M * (48*8)* 2*gain_error* x 
        x = self.M * (27*8)* 2 * x 
        print("M:", (self.M.item()*(27*8)* 2))
        #x = 6*gain_error* x 
        #x = 6* x
        #print("error_vector", AACIM_error_vector)
        x = add_error_by_value_act(x, AMEM_error_vector)
        #error_vector_AMEM = torch.randn_like(x) * (4/3)
        #x = x + error_vector_AMEM
        #x.round_() 
        #print("out", x[0,:,2,2])
        x = x + self.qo.zero_point    
        #x=2*x
        x.clamp_(0, 2.**self.act_num_bits-1.).round_()
        #x = 4* 1*x
        x = 1* x
        
        return x
    
        
class QSigmoid(QModule):

    def __init__(self, qi=True, qo=True, num_bits=9, lut_size=64):
        super(QSigmoid, self).__init__(qi=qi, qo=qo, num_bits=num_bits)
        self.num_bits = num_bits
        self.lut_size = lut_size
    
    def forward(self, x):
        if hasattr(self, 'qi'):
            self.qi.update(x)
            x = FakeQuantize.apply(x, self.qi)

        x = torch.sigmoid(x)

        if hasattr(self, 'qo'):
            self.qo.update(x)
            x = FakeQuantize.apply(x, self.qo)

        return x
    
    def freeze(self, qi=None, qo=None):
        if hasattr(self, 'qi') and qi is not None:
            raise ValueError('qi has been provided in init function.')
        if not hasattr(self, 'qi') and qi is None:
            raise ValueError('qi is not existed, should be provided.')

        if hasattr(self, 'qo') and qo is not None:
            raise ValueError('qo has been provided in init function.')
        if not hasattr(self, 'qo') and qo is None:
            raise ValueError('qo is not existed, should be provided.')

        if qi is not None:
            self.qi = qi
        if qo is not None:
            self.qo = qo

        lut_qx = torch.tensor(np.linspace(0, 2 ** self.num_bits - 1, self.lut_size), dtype=torch.uint8)
        lut_x = self.qi.dequantize_tensor(lut_qx)
        lut_y = torch.sigmoid(lut_x)
        lut_qy = self.qo.quantize_tensor(lut_y)

        self.register_buffer('lut_qy', lut_qy)
        self.register_buffer('lut_qx', lut_qx)


    def quantize_inference(self, x):
        y = interp(x, self.lut_qx, self.lut_qy)
        y = y.round_().clamp_(0., 2.**self.num_bits-1.)
        return y
