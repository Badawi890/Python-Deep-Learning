

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, recall_score, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

#  CvT Blocks 
class CvTBlock(nn.Module):
    def __init__(self, dim=32, heads=2, mlp_dim=64):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.mlp(x))
        return x.transpose(1, 2).view(B, C, H, W)

#  CvT Model 
class CvT(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv_embed = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.block = CvTBlock(32, heads=2, mlp_dim=64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.conv_embed(x)
        x = self.block(x)
        x = self.pool(x).squeeze()
        return self.fc(x)

#  Main 
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    # Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))
    ])

    trainset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=16, shuffle=True, num_workers=0)
    testloader = DataLoader(testset, batch_size=16, shuffle=False, num_workers=0)
    classes = trainset.classes

    # Model & Optimizer
    model = CvT().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Train 1 epoch
    print("\nTraining 1 epoch...")
    model.train()
    train_loss, train_correct = 0, 0
    for imgs, labels in tqdm(trainloader):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_correct += (out.argmax(1) == labels).sum().item()

    train_acc = train_correct / len(trainset)
    print(f"Train Loss: {train_loss/len(trainloader):.4f} | Train Acc: {train_acc*100:.2f}%")

    # Validation
    model.eval()
    val_loss, val_correct = 0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in testloader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            val_loss += criterion(out, labels).item()
            preds = out.argmax(1)
            val_correct += (preds == labels).sum().item()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    val_acc = val_correct / len(testset)
    print(f"Val Loss: {val_loss/len(testloader):.4f} | Val Acc: {val_acc*100:.2f}%")

    # Metrics
    cm = confusion_matrix(y_true, y_pred)
    sen = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    TN = cm.sum() - (cm.sum(0) + cm.sum(1) - np.diag(cm))
    FP = cm.sum(0) - np.diag(cm)
    spe = np.mean(TN / (TN + FP + 1e-10))

    print(f"\nMetrics -> Acc: {val_acc*100:.2f}%, Sen: {sen*100:.2f}%, Spe: {spe*100:.2f}%, F1: {f1*100:.2f}%")

    # Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Confusion Matrix (CvT - CIFAR-10)")
    plt.show()

if __name__ == '__main__':
    main()
