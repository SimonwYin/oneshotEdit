"""Flat Fisher and quantization types shared by the YOLOv8s implementation.

The file and type names are retained so serialized Fisher caches can still be
loaded. Estimation for BDD100K is implemented in utils.yolo_fisher.
"""
from collections import OrderedDict

import torch
from torch.nn.utils import parameters_to_vector


class QuantizedPointPillarsTensor:
    """Symmetric int8 tensor used by the communicated Fisher payload."""

    def __init__(self, quantized, scale):
        self.quantized = quantized.to(dtype=torch.int8)
        self.scale = float(scale)

    @classmethod
    def from_tensor(cls, tensor):
        tensor = tensor.detach()
        max_abs = float(tensor.abs().max().item()) if tensor.numel() else 0.0
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        quantized = torch.clamp(
            torch.round(tensor / scale), -127, 127).to(torch.int8)
        return cls(quantized, scale)

    def dequantize(self, reference):
        return self.quantized.to(
            device=reference.device, dtype=reference.dtype) * self.scale

    def communication_bits(self):
        return self.quantized.numel() * 8 + 32

    def numel(self):
        return self.quantized.numel()


class QuantizedLowRankPointPillarsMatrix:
    """Int8 U/S/V payload that never reconstructs a stored dense factor."""

    def __init__(self, u, s, v):
        self.u = QuantizedPointPillarsTensor.from_tensor(u)
        self.s = QuantizedPointPillarsTensor.from_tensor(s)
        self.v = QuantizedPointPillarsTensor.from_tensor(v)
        self.shape = (int(u.shape[0]), int(v.shape[1]))
        self.rank = int(s.numel())

    def _factors(self, reference):
        return (self.u.dequantize(reference),
                self.s.dequantize(reference),
                self.v.dequantize(reference))

    def left_matmul(self, matrix):
        """Return (U diag(S) V) @ matrix without materializing the factor."""
        u, s, v = self._factors(matrix)
        return u @ (s[:, None] * (v @ matrix))

    def right_matmul(self, matrix):
        """Return matrix @ (U diag(S) V) without materializing the factor."""
        u, s, v = self._factors(matrix)
        return ((matrix @ u) * s[None, :]) @ v

    def communication_bits(self):
        return (self.u.communication_bits() + self.s.communication_bits() +
                self.v.communication_bits())

    def numel(self):
        return self.u.numel() + self.s.numel() + self.v.numel()


class PointPillarsKFAC:
    def __init__(self, model, data, blocks):
        self.data = OrderedDict(data)
        self.blocks = blocks
        self.param_layout = []
        offset = 0
        for name, param in model.named_parameters():
            self.param_layout.append((name, offset, offset + param.numel(),
                                      tuple(param.shape)))
            offset += param.numel()
        self.numel = offset
        self.is_pointpillars_kfac = True

    def mv_flat(self, vector):
        if vector.numel() != self.numel:
            raise ValueError(
                f'PointPillars Fisher expected {self.numel} values, got {vector.numel()}.')
        result = torch.zeros_like(vector)
        layout = {name: (start, end, shape)
                  for name, start, end, shape in self.param_layout}
        for block in self.blocks:
            values = self.data[block['id']]
            if block['kind'] == 'diag':
                diagonal = values[0]
                if isinstance(diagonal, QuantizedPointPillarsTensor):
                    diagonal = diagonal.dequantize(vector)
                else:
                    diagonal = diagonal.to(vector)
                for param_name in block['params']:
                    start, end, _ = layout[param_name]
                    result[start:end] = diagonal * vector[start:end]
                continue

            a_factor, g_factor = values
            weight_name = block['weight']
            start, end, shape = layout[weight_name]
            weight = vector[start:end].view(shape)
            matrix = weight.reshape(weight.shape[0], -1)
            if block.get('bias') is not None:
                b_start, b_end, _ = layout[block['bias']]
                matrix = torch.cat([matrix, vector[b_start:b_end, None]], dim=1)
            if isinstance(g_factor, QuantizedLowRankPointPillarsMatrix):
                transformed = g_factor.left_matmul(matrix)
            else:
                transformed = g_factor.to(vector) @ matrix
            if isinstance(a_factor, QuantizedLowRankPointPillarsMatrix):
                transformed = a_factor.right_matmul(transformed)
            else:
                transformed = transformed @ a_factor.to(vector)
            result[start:end] = transformed[:, :weight.numel() // weight.shape[0]].reshape(-1)
            if block.get('bias') is not None:
                result[b_start:b_end] = transformed[:, -1]
        return result

    def mv(self, vector):
        if torch.is_tensor(vector):
            return self.mv_flat(vector)
        raise TypeError('Original PointPillars K-FAC uses flat tensor vectors.')
