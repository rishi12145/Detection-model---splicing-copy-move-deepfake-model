import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from datasets.copy_move_dataset import CopyMoveDataset

import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from datasets.copy_move_dataset import CopyMoveDataset
from models.copy_move_model import CopyMoveModel
from utils.metrics import compute_metrics
import os

# Set paths
train_dir = 'data/copy_move/train'
val_dir = 'data/copy_move/val'
report_path = 'results/reports/copy_move_report.txt'

# Transforms
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Load datasets
train_dataset = CopyMoveDataset(train_dir, transform=transform)
val_dataset = CopyMoveDataset(val_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Model, Loss, Optimizer
model = CopyMoveModel()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss:.4f}")

# Evaluation
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

metrics = compute_metrics(all_labels, all_preds)

# Save report
os.makedirs('results/reports', exist_ok=True)
with open(report_path, 'w') as f:
    for key, value in metrics.items():
        f.write(f"{key}: {value:.4f}\n")

print("\n📊 Evaluation Results:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")
