"""Multi-ROI anti-spoofing model: shared DINOv2-with-registers backbone, fusion transformer, 3 heads."""
import timm
import torch
from torch import nn

BACKBONE = "vit_base_patch14_reg4_dinov2.lvd142m"


class MultiROIFAS(nn.Module):
    def __init__(self, rois, n_attacks, backbone=BACKBONE, train_blocks=1, fusion_layers=2,
                 roi_drop=0.15, pretrained=True):
        super().__init__()
        self.rois, self.roi_drop = tuple(rois), roi_drop
        self.vit = timm.create_model(backbone, pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        self.vit.requires_grad_(False)
        self.n_frozen = len(self.vit.blocks) - train_blocks
        for blk in self.vit.blocks[self.n_frozen:]:
            blk.requires_grad_(True)
        self.vit.norm.requires_grad_(True)

        d = self.vit.embed_dim
        self.proj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.roi_embed = nn.Parameter(torch.zeros(len(self.rois), d))
        self.fuse_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.roi_embed, std=0.02)
        nn.init.trunc_normal_(self.fuse_token, std=0.02)
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.fusion = (nn.TransformerEncoder(layer, fusion_layers, enable_nested_tensor=False)
                       if fusion_layers else None)
        self.norm = nn.LayerNorm(d)
        self.head_spoof = nn.Linear(d, 1)
        self.head_attack = nn.Linear(d, n_attacks)
        self.head_roi = nn.Linear(d, 1)

    def encode(self, x):
        vit = self.vit
        with torch.no_grad():
            t = vit.norm_pre(vit._pos_embed(vit.patch_embed(x)))
            for blk in vit.blocks[:self.n_frozen]:
                t = blk(t)
        for blk in vit.blocks[self.n_frozen:]:
            t = blk(t)
        t = vit.norm(t)
        return self.proj(torch.cat([t[:, 0], t[:, vit.num_prefix_tokens:].mean(1)], -1))

    def forward(self, x):
        tok = torch.stack([self.encode(x[r]) for r in self.rois], 1) + self.roi_embed
        b, n, _ = tok.shape
        if self.fusion is None:
            z = tok.mean(1)
        else:
            pad = None
            if self.training and self.roi_drop > 0 and n > 1:
                drop = torch.rand(b, n, device=tok.device) < self.roi_drop
                drop[drop.all(1), 0] = False
                pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=tok.device), drop], 1)
            z = self.fusion(torch.cat([self.fuse_token.expand(b, -1, -1), tok], 1), src_key_padding_mask=pad)[:, 0]
        z = self.norm(z)
        return {"spoof": self.head_spoof(z).squeeze(-1), "attack": self.head_attack(z),
                "roi": self.head_roi(tok).squeeze(-1)}

    def param_groups(self, backbone_lr, head_lr, weight_decay):
        bb = [p for p in self.vit.parameters() if p.requires_grad]
        head = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("vit.")]
        return [{"params": bb, "lr": backbone_lr, "weight_decay": weight_decay},
                {"params": head, "lr": head_lr, "weight_decay": weight_decay}]

    def trainable_state_dict(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names}
