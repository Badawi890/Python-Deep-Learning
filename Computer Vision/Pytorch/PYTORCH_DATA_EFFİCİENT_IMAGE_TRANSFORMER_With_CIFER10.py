
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, recall_score, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import random


def main():
    # Cihaz ve model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan cihaz: {device}")

    model_name = "facebook/deit-small-patch16-224"
    processor = AutoImageProcessor.from_pretrained(model_name)

    # CIFAR-10 için 10 sınıfa göre ayarlama
    model = AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=10,
        ignore_mismatched_sizes=True
    ).to(device)

 
    # CIFAR-10 veri seti 

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.CIFAR10(root="./data", train=True, transform=transform, download=True)
    testset = datasets.CIFAR10(root="./data", train=False, transform=transform, download=True)
    classes = dataset.classes

    # Küçük subset (örneğin 5000 örnek) → eğitim hızlı olur
    subset_size = 5000
    subset_indices = random.sample(range(len(dataset)), subset_size)
    dataset = Subset(dataset, subset_indices)

    # Eğitim / doğrulama oranı (%80 / %20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=0)

  
    # Eğitim ayarları
   
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    EPOCHS = 1

   
    # Eğitim döngüsü

    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs).logits
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Doğrulama 
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs).logits
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = outputs.max(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_losses.append(val_loss / len(val_loader))
        val_accs.append(100 * val_correct / val_total)

        print(f"\nEpoch [{epoch+1}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss/len(val_loader):.4f} "
              f"| Train Acc: {train_acc:.2f}% | Val Acc: {100 * val_correct / val_total:.2f}%")


    # Test Performansı

    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs).logits
            _, preds = outputs.max(1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    sen = recall_score(y_true, y_pred, average='macro')
    spe = precision_score(y_true, y_pred, average='macro')

    print("\n=== Test Sonuçları ===")
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Sensitivity (Recall): {sen*100:.2f}%")
    print(f"Specificity (Precision): {spe*100:.2f}%")
    print(f"F1-Score : {f1*100:.2f}%")

    #  Confusion Matrix

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title("DeiT-Small - CIFAR-10 Confusion Matrix")
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gerçek")
    plt.show()



# Windows güvenliği
if __name__ == "__main__":
    main()
