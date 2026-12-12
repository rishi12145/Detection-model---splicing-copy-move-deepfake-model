import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datasets.splicing_dataset import SplicingDataset


import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from datasets.splicing_dataset import SplicingDataset
from models.splicing_model import SplicingModel
from utils.metrics import compute_metrics
import os

# 📂 Paths
train_dir = 'data/splicing/train'
val_dir = 'data/splicing/val'
report_path = 'results/reports/splicing_report.txt'

# 🧰 Image transforms
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# 📦 Datasets & Loaders
train_dataset = SplicingDataset(train_dir, transform=transform)
val_dataset = SplicingDataset(val_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# ⚙️ Model setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SplicingModel().to(device)

# ⚖️ Handle class imbalance: [real=0, forged=1]
# real: 593, forged: 384 in training set
weights = torch.tensor([1.0, 593.0 / 384.0], dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 🔁 Training loop
EPOCHS = 20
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

    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

# 📊 Evaluation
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

# 📁 Save Report
os.makedirs('results/reports', exist_ok=True)
with open(report_path, 'w') as f:
    for key, value in metrics.items():
        f.write(f"{key}: {value:.4f}\n")

# ✅ Print results
print("\n📊 Evaluation Results:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")
