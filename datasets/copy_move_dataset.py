from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os

class CopyMoveDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.real_dir = os.path.join(root_dir, 'real')
        self.forged_dir = os.path.join(root_dir, 'forged')
        self.transform = transform

        self.image_paths = []
        self.labels = []

        for img_name in os.listdir(self.real_dir):
            self.image_paths.append(os.path.join(self.real_dir, img_name))
            self.labels.append(0)  # 0 = real

        for img_name in os.listdir(self.forged_dir):
            self.image_paths.append(os.path.join(self.forged_dir, img_name))
            self.labels.append(1)  # 1 = forged

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, label
