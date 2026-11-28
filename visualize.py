import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from dataset import CrossSpectralDataset
from model import CrossSpectralViT

def generate_attention_heatmap(checkpoint_path="checkpoints/best_fused.pt", sample_idx=0, save_path="attention_proof.png"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Dataset & Model
    ds = CrossSpectralDataset("data/visible", "data/infrared", is_train=False)
    sample = ds[sample_idx]
    
    rgb_tensor = sample["rgb"].unsqueeze(0).to(device)         # [1, 3, 224, 224]
    thermal_tensor = sample["thermal"].unsqueeze(0).to(device) # [1, 3, 224, 224]
    
    model = CrossSpectralViT(pretrained=False, mode="fused").to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # 2. Forward Pass with Attention Extraction
    with torch.no_grad():
        logits, (attn_r2t, attn_t2r) = model(rgb_tensor, thermal_tensor, return_weights=True)
        prob = torch.sigmoid(logits).item()

    # 3. Extract [CLS] token attention over the 196 spatial patches (14x14 grid)
    # attn_r2t shape: [1, 197, 197] -> Row 0 is [CLS], Columns 1:197 are spatial patches
    cls_attn = attn_r2t[0, 0, 1:].cpu().numpy()
    attn_grid = cls_attn.reshape(14, 14)
    
    # Normalize heatmap between 0 and 1
    attn_grid = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)

    # 4. Load raw images for side-by-side visualization
    fname = sample["filename"]
    raw_rgb = Image.open(f"data/visible/{fname}").resize((224, 224))
    raw_thermal = Image.open(f"data/infrared/{fname}").resize((224, 224))

    # 5. Plot 3-Panel Research Figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(raw_rgb)
    axes[0].set_title("Visible Spectrum (RGB)")
    axes[0].axis("off")

    axes[1].imshow(raw_thermal)
    axes[1].set_title("Thermal Infrared (LWIR)")
    axes[1].axis("off")

    axes[2].imshow(raw_thermal)
    axes[2].imshow(attn_grid, cmap="jet", alpha=0.5, extent=(0, 224, 224, 0), interpolation="bilinear")
    axes[2].set_title(f"Cross-Attention Overlay (Conf: {prob:.2f})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved attention visualization to {save_path}")

if __name__ == "__main__":
    generate_attention_heatmap()