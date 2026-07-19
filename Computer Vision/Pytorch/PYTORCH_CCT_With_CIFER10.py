
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import random

#  Config 
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 1
BATCH_SIZE = 64   # smaller for faster iteration
LR = 3e-4
NUM_WORKERS = 2   # safe for most Windows setups
CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

torch.backends.cudnn.benchmark = True  # GPU autotuning

#  Model Components 
class ConvTokenizer(nn.Module):
    def __init__(self, in_ch=3, embed_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, embed_dim//2, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim//2, embed_dim, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 2, 1), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.net(x)
        B, D, H, W = x.shape
        return x.flatten(2).transpose(1, 2)

class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=2):
        super().__init__()
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

class TransformerBlock(nn.Module):
    def __init__(self, dim=64, heads=4, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x

class CCT(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.tokenizer = ConvTokenizer()
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(3)])  # fewer layers for speed
        self.norm = nn.LayerNorm(64)
        self.pool = nn.Linear(64, 1)
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.tokenizer(x)
        x = self.blocks(x)
        x = self.norm(x)
        attn = torch.softmax(self.pool(x).squeeze(-1), dim=1).unsqueeze(-1)
        x = (attn * x).sum(1)
        return self.head(x)

#  Main Training Script 
def main():
    # Data
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # Model & Optimizer
    model = CCT().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for imgs, labels in trainloader:
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {total_loss/total:.4f} | Train Acc: {correct/total:.4f}")

    # Evaluation
    model.eval()
    val_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in testloader:
            imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(1)

            val_loss += loss.item() * imgs.size(0)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    val_loss /= total
    val_acc = correct / total
    print(f"Validation Loss: {val_loss:.4f}% | Validation Acc: {val_acc:.4f}%")

    # Metrics
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, digits=4, output_dict=True)

    acc = report['accuracy']
    sensitivity = np.mean([report[str(i)]['recall'] for i in range(10)])
    specificity = np.mean([report[str(i)]['precision'] for i in range(10)])
    f1 = np.mean([report[str(i)]['f1-score'] for i in range(10)])

    print("\nPerformance Metrics:")
    print(f"Accuracy: {acc:.4f}%\nSensitivity: {sensitivity:.4f}%\nSpecificity: {specificity:.4f}%\nF1-score: {f1:.4f}%")

    # Confusion Matrix Visualization
    plt.figure(figsize=(9, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix (CCT - CIFAR-10)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.show()


#   Windows Güvenlik Bloğu
if __name__ == '__main__':
    main()