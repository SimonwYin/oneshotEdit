# -*- coding: latin-1 -*-
import numpy as np
import os
import torch
from torchvision import datasets, transforms
from torch import nn
import torch.nn.functional as F
from torch import Tensor
import torchvision


# ----------------------------------------------------------------------
#  用于劫持替换 YOLOv8 官方分类损失�?Focal Loss 模块 (New!)
# ----------------------------------------------------------------------
class YOLOv8FocalBCE(nn.Module):
    """
    替换 Ultralytics 内部�?BCEWithLogitsLoss�?
    实现�?easy examples 的降�?(Gamma) 以及�?rare classes 的加�?(class_weights)�?
    """
    def __init__(self, gamma=2.0, class_weights=None):
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, pred, target):
        loss = self.bce(pred, target)
        pred_prob = torch.sigmoid(pred)
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss = loss * modulating_factor

        if self.class_weights is not None:
            # 将类权重扩展到与预测张量相同的维�?
            cw = self.class_weights.to(pred.device)
            cw = cw / cw.sum() * cw.numel()  # 归一化，保持梯度整体量级稳定
            shape = [1] * pred.dim()
            shape[-1] = cw.shape[0]
            cw = cw.view(*shape)
            loss = loss * cw

        return loss




class MNISTCNN(nn.Module):
    def __init__(self, bias = False, n_out = 10):
        super(MNISTCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias = bias)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias = bias)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128, bias = bias)
        self.fc2 = nn.Linear(128, n_out, bias = bias)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))  
        x = self.pool(x)  
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class FedNet(nn.Module):
    def __init__(self, bias = False, n_out=10):
        super(FedNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, bias=bias)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, bias=bias)
        self.fc1 = nn.Linear(64*5*5, 512, bias=bias)
        self.fc2 = nn.Linear(512, 128, bias=bias)
        self.fc3 = nn.Linear(128, n_out, bias=bias)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x



class NISTNet(nn.Module):
    def __init__(self, bias = False, n_out=62) -> None:
        super(NISTNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2, bias=bias)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2, bias=bias)
        self.fc1 = nn.Linear(7 * 7 * 64, 2048, bias=bias)
        self.fc2 = nn.Linear(2048, n_out, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 7 * 7 * 64)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def ResNet18_pretrained(n_c):
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    net.conv1 = nn.Conv2d(
        in_channels=3, 
        out_channels=64, 
        kernel_size=3, 
        stride=1, 
        padding=1, 
        bias=False
    )
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(net.fc.in_features, n_c)
    return net


def get_model(model, n_c, bias=False, dataset='CIFAR10', img_size=None):
    if model == 'resnet18_pretrained':
        return ResNet18_pretrained(n_c)
    if model == 'cnn':
        return FedNet(bias=bias, n_out=n_c)
    if model == 'mnistcnn':
        return MNISTCNN()
    if model == 'nistcnn':
        return NISTNet(bias=bias, n_out=n_c)
    if model == 'yolov8s':
        return UltralyticsYOLOWrapper(model_size=model, nc=n_c)
    raise ValueError(f'Unsupported paper model: {model}')


class UltralyticsYOLOWrapper(nn.Module):
    """
    Thin wrapper around Ultralytics YOLOv8 that exposes the underlying
    PyTorch model so it is fully compatible with the FL framework's
    `parameters_to_vector` / `vector_to_parameters` / Fisher computation.
    """

    _YOLO_SIZE_MAP = {
        'yolov8s': 'yolov8s.pt',
    }

    def __init__(self, model_size='yolov8s', nc=10, img_size=640, pretrained=True):
        super().__init__()
        self.nc = nc
        self.img_size = img_size
        self.model_size = model_size

        if pretrained:
            self._load_yolo()

    def _load_yolo(self):
        from ultralytics import YOLO
        import tempfile, os

        pt_path = self._YOLO_SIZE_MAP.get(self.model_size, 'yolov8s.pt')

        scale_map = {
            'yolov8s': (0.33, 0.50),
        }
        depth_multiple, width_multiple = scale_map.get(self.model_size, (0.33, 0.50))

        yaml_content = f"""
# Parameters
nc: {self.nc}
depth_multiple: {depth_multiple}
width_multiple: {width_multiple}

# YOLOv8 backbone
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]
  - [-1, 3, C2f, [128, True]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [-1, 6, C2f, [256, True]]
  - [-1, 1, Conv, [512, 3, 2]]
  - [-1, 6, C2f, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]
  - [-1, 3, C2f, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]

# YOLOv8 head
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 3, C2f, [512]]

  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 3, C2f, [256]]

  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 3, C2f, [512]]

  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 3, C2f, [1024]]

  - [[15, 18, 21], 1, Detect, [nc]]
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content.strip())
            yaml_path = f.name

        try:
            yolo_instance = YOLO(yaml_path).load(pt_path)
            self._yolo_container = [yolo_instance]
            self.yolo_model = yolo_instance.model
        finally:
            os.unlink(yaml_path)

    @property
    def yolo(self):
        if not hasattr(self, '_yolo_container'):
            self._load_yolo()
        return self._yolo_container[0]

    def forward(self, x):
        out = self.yolo_model(x)
        
        if isinstance(out, tuple) or isinstance(out, list):
            preds = out[0]  
        else:
            preds = out
            
        cls_logits = preds[:, 4:4+self.nc, :]
        return cls_logits.mean(dim=2)

    def train_step(self, images, labels, device='cuda', class_weights=None, focal_gamma=2.0):
        # 1. 动态加载真正的 YOLOv8 损失函数
        if getattr(self, 'criterion', None) is None:
            import copy
            from ultralytics.cfg import DEFAULT_CFG

            # --- 修复 args 字典报错 ---
            if not hasattr(self.yolo_model, 'args') or isinstance(self.yolo_model.args, dict):
                args_obj = copy.deepcopy(DEFAULT_CFG)
                if hasattr(self.yolo_model, 'args') and isinstance(self.yolo_model.args, dict):
                    for k, v in self.yolo_model.args.items():
                        setattr(args_obj, k, v)
                self.yolo_model.args = args_obj

            try:
                from ultralytics.utils.loss import v8DetectionLoss
                self.criterion = v8DetectionLoss(self.yolo_model)
            except ImportError:
                from ultralytics.models.yolo.detect.train import Loss
                self.criterion = Loss(self.yolo_model)

            # =================== 核心神操�?===================
            # 直接将官方的分类 BCE 劫持替换为我们自定义的带权重�?Focal Loss
            self.criterion.bce = YOLOv8FocalBCE(gamma=focal_gamma, class_weights=class_weights)
            # =================================================

        # 2. �?FL 的标签格式转换为 Ultralytics 原生 Loss 期望的字典格�?
        cls_list, bboxes_list, batch_idx_list = [], [], []
        for b, label_tensor in enumerate(labels):
            if label_tensor.shape[0] > 0:
                cls_list.append(label_tensor[:, 0:1].to(device))
                bboxes_list.append(label_tensor[:, 1:5].to(device))
                batch_idx_list.append(torch.full((label_tensor.shape[0],), b, device=device, dtype=torch.long))

        if len(cls_list) > 0:
            batch = {
                'img': images,
                'cls': torch.cat(cls_list, dim=0),
                'bboxes': torch.cat(bboxes_list, dim=0),
                'batch_idx': torch.cat(batch_idx_list, dim=0)
            }
        else:
            batch = {
                'img': images,
                'cls': torch.zeros((0, 1), device=device),
                'bboxes': torch.zeros((0, 4), device=device),
                'batch_idx': torch.zeros((0,), device=device, dtype=torch.long)
            }

        # 3. 前向传播
        preds = self.yolo_model(images)

        # 4. 计算原始 YOLOv8 损失 
        # (由于我们在初始化时劫持了 self.criterion.bce，此时内部会自动运算你的 Focal Loss)
        loss_raw, loss_items = self.criterion(preds, batch)

        loss_raw = loss_raw / images.shape[0]

        # 5. 直接返回自带计算图和准确梯度�?loss_raw
        return loss_raw

    def parameters(self, recurse=True):
        return self.yolo.model.parameters(recurse=recurse)

    def state_dict(self, *args, **kwargs):
        return self.yolo.model.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self.yolo.model.load_state_dict(*args, **kwargs)
