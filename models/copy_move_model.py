import torch.nn as nn
import torch.nn.functional as F

class CopyMoveModel(nn.Module):
    def __init__(self):
        super(CopyMoveModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)   # (3,128,128) -> (16,128,128)
        self.pool = nn.MaxPool2d(2, 2)                # -> (16,64,64)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  # -> (32,64,64)
        self.pool2 = nn.MaxPool2d(2, 2)               # -> (32,32,32)

        self.fc1 = nn.Linear(32 * 32 * 32, 128)
        self.fc2 = nn.Linear(128, 2)  # 2 classes: real, forged

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # -> (16,64,64)
        x = self.pool2(F.relu(self.conv2(x)))  # -> (32,32,32)
        x = x.view(x.size(0), -1)              # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
