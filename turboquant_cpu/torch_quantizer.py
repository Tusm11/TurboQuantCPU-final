import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, Dict, Any

class TurboQuantSTE(torch.autograd.Function):
    """
    Straight-Through Estimator (STE) for TurboQuant.
    During forward, it quantizes and dequantizes the input.
    During backward, it passes the gradient through as-is.
    """
    @staticmethod
    def forward(ctx, x, quantizer):
        indices = quantizer.encode(x)
        x_hat = quantizer.decode(indices, x.shape)
        return x_hat

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class TorchTurboQuant:
    """CPU-Optimized TurboQuant with 2-bit Bit-Packing."""
    def __init__(self, bits: int = 2, dim: int = 768, block_size: int = 1024, device: str = "cpu"):
        self.bits = bits
        self.dim = dim
        self.block_size = block_size
        self.device = device
        
        if bits == 1:
            val = np.sqrt(2.0 / np.pi)
            self.codebook = torch.tensor([-val, val], device=device).float()
        elif bits == 2:
            self.codebook = torch.tensor([-1.51, -0.453, 0.453, 1.51], device=device).float()
            
        torch.manual_seed(42)
        R = torch.randn(block_size, block_size, device=device)
        Q, _ = torch.linalg.qr(R)
        self.Q = Q.contiguous()
        self.QT = Q.t().contiguous()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.view(-1, self.block_size)
        y = torch.matmul(x_flat, self.Q)
        y_unsqueezed = y.unsqueeze(-1)
        indices = torch.argmin(torch.abs(y_unsqueezed - self.codebook), dim=-1).to(torch.uint8)
        
        # 4:1 Bit-Packing for CPU RAM efficiency
        reshaped = indices.view(-1, 4)
        packed = (reshaped[:, 0] << 6) | (reshaped[:, 1] << 4) | (reshaped[:, 2] << 2) | reshaped[:, 3]
        return packed

    def decode(self, packed_indices: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
        i0 = (packed_indices >> 6) & 0x03
        i1 = (packed_indices >> 4) & 0x03
        i2 = (packed_indices >> 2) & 0x03
        i3 = packed_indices & 0x03
        indices = torch.stack([i0, i1, i2, i3], dim=-1).view(-1)
        y_hat = self.codebook[indices.long()]
        y_hat_flat = y_hat.view(-1, self.block_size)
        x_hat_flat = torch.matmul(y_hat_flat, self.QT)
        return x_hat_flat.view(target_shape)

class TurboQATLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, bits=2, block_size=1024):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        self.tq = TorchTurboQuant(bits=bits, dim=self.weight.numel(), block_size=block_size)

    def forward(self, x):
        w_quant = TurboQuantSTE.apply(self.weight, self.tq)
        return torch.nn.functional.linear(x, w_quant, self.bias)

def wrap_model_for_training(model: nn.Module, bits: int = 2, block_size: int = 1024):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            has_bias = module.bias is not None
            new_layer = TurboQATLinear(module.in_features, module.out_features, 
                                      bias=has_bias, bits=bits, block_size=block_size)
            new_layer.weight.data.copy_(module.weight.data)
            if has_bias:
                new_layer.bias.data.copy_(module.bias.data)
            setattr(model, name, new_layer)
        else:
            wrap_model_for_training(module, bits=bits, block_size=block_size)
    return model
