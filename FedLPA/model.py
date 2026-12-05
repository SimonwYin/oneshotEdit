import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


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
        x = self.pool(F.relu(self.conv2(x)))  # First pooling
        x = self.pool(x)  # Second pooling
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
    """Implementation of the model used in the LEAF paper for training on
    FEMNIST data."""

    # pylint: disable=too-many-instance-attributes
    def __init__(self, bias = False, n_out=62) -> None:
        super(NISTNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2, bias=bias)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2, bias=bias)
        self.fc1 = nn.Linear(7 * 7 * 64, 2048, bias=bias)
        self.fc2 = nn.Linear(2048, n_out, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """Forward step in training."""

        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 7 * 7 * 64)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
