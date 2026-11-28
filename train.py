import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import CrossSpectralDataset
from model import CrossSpectralViT

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_metrics(preds, targets):
    """Computes Accuracy and F1-Score for binary classification."""
    probs = torch.sigmoid(preds)
    binary_preds = (probs > 0.5).float()
    
    tp = ((binary_preds == 1) & (targets == 1)).sum().item()
    tn = ((binary_preds == 0) & (targets == 0)).sum().item()
    fp = ((binary_preds == 1) & (targets == 0)).sum().item()
    fn = ((binary_preds == 0) & (targets == 1)).sum().item()
    
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    return acc, f1

def train_experiment(mode="fused", epochs=5, batch_size=8, pretrained=True):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Starting Experiment | Mode: {mode.upper()} | Device: {device} ---")

    # 1. Load Datasets
    train_ds = CrossSpectralDataset("data/visible", "data/infrared", is_train=True)
    val_ds = CrossSpectralDataset("data/visible", "data/infrared", is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 2. Initialize Model
    model = CrossSpectralViT(pretrained=pretrained, mode=mode).to(device)

    # 3. Differential Learning Rates (Protect pretrained backbones, train new fusion fast)
    backbone_params = list(model.rgb_backbone.parameters()) + list(model.thermal_backbone.parameters())
    head_params = list(model.classifier.parameters())
    if mode == "fused":
        head_params += list(model.cross_attn.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 1e-5},
        {"params": head_params, "lr": 1e-4}
    ], weight_decay=1e-2)

    criterion = nn.BCEWithLogitsLoss()
    best_f1 = 0.0

    # 4. Training & Validation Loop
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for batch in train_loader:
            rgb = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            labels = batch["label"].unsqueeze(1).to(device)  # [B, 1]

            optimizer.zero_grad()
            logits, _ = model(rgb, thermal, return_weights=False)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation Pass
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                rgb = batch["rgb"].to(device)
                thermal = batch["thermal"].to(device)
                labels = batch["label"].unsqueeze(1).to(device)

                logits, _ = model(rgb, thermal, return_weights=False)
                all_preds.append(logits.cpu())
                all_targets.append(labels.cpu())

        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        val_acc, val_f1 = compute_metrics(all_preds, all_targets)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        # Save best checkpoint for attention visualization
        if val_f1 >= best_f1:
            best_f1 = val_f1
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/best_{mode}.pt")

    print(f"Finished {mode.upper()} | Best Val F1: {best_f1:.4f}")
    return best_f1

if __name__ == "__main__":
    # Local CPU sanity check (1 epoch, unpretrained so it runs in 2 seconds without downloading)
    train_experiment(mode="fused", epochs=1, batch_size=2, pretrained=False)