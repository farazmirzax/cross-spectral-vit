import torch
import torch.nn as nn
import timm

class BidirectionalCrossAttention(nn.Module):
    """
    Fuses RGB and Thermal token sequences via bidirectional multi-head cross-attention.
    Allows each modality to dynamically attend to informative spatial patches in the other.
    """
    def __init__(self, embed_dim=192, num_heads=4, dropout=0.1):
        super().__init__()
        # RGB acts as Query; Thermal acts as Key and Value
        self.rgb_to_thermal_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        # Thermal acts as Query; RGB acts as Key and Value
        self.thermal_to_rgb_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        
        self.norm_rgb = nn.LayerNorm(embed_dim)
        self.norm_thermal = nn.LayerNorm(embed_dim)

    def forward(self, rgb_tokens, thermal_tokens, return_weights=False):
        # Input shapes: [Batch, 197, 192]
        
        # 1. RGB queries Thermal (finds heat signatures corresponding to visual patches)
        rgb_attended, attn_weights_r2t = self.rgb_to_thermal_attn(
            query=rgb_tokens,
            key=thermal_tokens,
            value=thermal_tokens,
            need_weights=return_weights
        )
        # Residual connection + LayerNorm
        rgb_fused = self.norm_rgb(rgb_tokens + rgb_attended)

        # 2. Thermal queries RGB (finds sharp edges/context corresponding to heat blobs)
        thermal_attended, attn_weights_t2r = self.thermal_to_rgb_attn(
            query=thermal_tokens,
            key=rgb_tokens,
            value=rgb_tokens,
            need_weights=return_weights
        )
        thermal_fused = self.norm_thermal(thermal_tokens + thermal_attended)

        return rgb_fused, thermal_fused, (attn_weights_r2t, attn_weights_t2r)


class CrossSpectralViT(nn.Module):
    """
    Dual-Stream Vision Transformer supporting 3 ablation modes:
    - 'rgb_only': Baseline using only visible spectrum
    - 'thermal_only': Baseline using only infrared spectrum
    - 'fused': Full Dual-Stream with Bidirectional Cross-Attention
    """
    def __init__(self, model_name="vit_tiny_patch16_224", pretrained=True, mode="fused"):
        super().__init__()
        assert mode in ["rgb_only", "thermal_only", "fused"], "Invalid mode!"
        self.mode = mode

        # Load pretrained ViT backbones without their final classification heads
        self.rgb_backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.thermal_backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        
        embed_dim = self.rgb_backbone.embed_dim  # 192 for vit_tiny

        if self.mode == "fused":
            self.cross_attn = BidirectionalCrossAttention(embed_dim=embed_dim, num_heads=4)
            classifier_in_dim = embed_dim * 2  # Concatenating pooled RGB + Thermal [CLS] tokens
        else:
            classifier_in_dim = embed_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_in_dim),
            nn.Linear(classifier_in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)  # Binary logit output (e.g., Target Present vs. Absent)
        )

    def forward(self, rgb, thermal, return_weights=False):
        if self.mode == "rgb_only":
            # forward_features returns all patch tokens: [B, 197, 192]
            rgb_tokens = self.rgb_backbone.forward_features(rgb)
            cls_token = rgb_tokens[:, 0]  # Extract [CLS] token -> [B, 192]
            logits = self.classifier(cls_token)
            return logits, None

        elif self.mode == "thermal_only":
            thermal_tokens = self.thermal_backbone.forward_features(thermal)
            cls_token = thermal_tokens[:, 0]
            logits = self.classifier(cls_token)
            return logits, None

        elif self.mode == "fused":
            rgb_tokens = self.rgb_backbone.forward_features(rgb)          # [B, 197, 192]
            thermal_tokens = self.thermal_backbone.forward_features(thermal)  # [B, 197, 192]

            rgb_fused, thermal_fused, attn_weights = self.cross_attn(
                rgb_tokens, thermal_tokens, return_weights=return_weights
            )

            # Extract [CLS] tokens from both fused streams and concatenate -> [B, 384]
            fused_cls = torch.cat([rgb_fused[:, 0], thermal_fused[:, 0]], dim=-1)
            logits = self.classifier(fused_cls)
            return logits, attn_weights


# Sanity Check: Verify all 3 ablation modes and inspect attention weight tensor shapes
if __name__ == "__main__":
    dummy_rgb = torch.randn(2, 3, 224, 224)
    dummy_thermal = torch.randn(2, 3, 224, 224)

    for mode in ["rgb_only", "thermal_only", "fused"]:
        model = CrossSpectralViT(pretrained=False, mode=mode)
        logits, weights = model(dummy_rgb, dummy_thermal, return_weights=True)
        print(f"Mode: {mode:12s} | Logits Shape: {logits.shape}")
        if weights is not None:
            print(f"   -> RGB-to-Thermal Attention Matrix Shape: {weights[0].shape}")