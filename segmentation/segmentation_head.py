import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import VOCSegmentation
from torch.utils.data import DataLoader
from functools import partial
import torch.nn.functional as F

# ----------------------------------------
# VisionTransformerUpHead (from your posted code)
# ----------------------------------------
class VisionTransformerUpHead(nn.Module):
    def __init__(self, img_size=512, embed_dim=384, num_classes=21,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), num_conv=4,
                 upsampling_method='bilinear', num_upsampe_layer=4, conv3x3_conv1x1=True):
        super().__init__()
        self.img_size = img_size
        self.num_classes = num_classes
        self.norm = norm_layer(embed_dim)
        self.num_conv = num_conv
        self.upsampling_method = upsampling_method
        self.num_upsampe_layer = num_upsampe_layer
        self.conv3x3_conv1x1 = conv3x3_conv1x1
        self.align_corners = False

        out_channel = self.num_classes

        if self.num_conv == 2:
            if self.conv3x3_conv1x1:
                self.conv_0 = nn.Conv2d(embed_dim, 256, kernel_size=3, stride=1, padding=1)
            else:
                self.conv_0 = nn.Conv2d(embed_dim, 256, 1, 1)
            self.conv_1 = nn.Conv2d(256, out_channel, 1, 1)
            self.syncbn_fc_0 = nn.BatchNorm2d(256)

        elif self.num_conv == 4:
            self.conv_0 = nn.Conv2d(embed_dim, 256, 3, 1, 1)
            self.conv_1 = nn.Conv2d(256, 256, 3, 1, 1)
            self.conv_2 = nn.Conv2d(256, 256, 3, 1, 1)
            self.conv_3 = nn.Conv2d(256, 256, 3, 1, 1)
            self.conv_4 = nn.Conv2d(256, out_channel, 1, 1)

            self.syncbn_fc_0 = nn.BatchNorm2d(256)
            self.syncbn_fc_1 = nn.BatchNorm2d(256)
            self.syncbn_fc_2 = nn.BatchNorm2d(256)
            self.syncbn_fc_3 = nn.BatchNorm2d(256)

    def forward(self, x):
        # x shape: [B, N, C]
        # Remove class token if present, but here assume no CLS token
        x = self.norm(x)
        n, hw, c = x.shape
        h = w = int(math.sqrt(hw))
        x = x.transpose(1, 2).reshape(n, c, h, w)  # [B, C, H, W]

        if self.upsampling_method == 'bilinear':
            if self.num_conv == 2:
                if self.num_upsampe_layer == 2:
                    x = self.conv_0(x)
                    x = self.syncbn_fc_0(x)
                    x = F.relu(x, inplace=True)
                    x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=self.align_corners)
                    x = self.conv_1(x)
                    x = F.interpolate(x, size=self.img_size, mode='bilinear', align_corners=self.align_corners)
                elif self.num_upsampe_layer == 1:
                    x = self.conv_0(x)
                    x = self.syncbn_fc_0(x)
                    x = F.relu(x, inplace=True)
                    x = self.conv_1(x)
                    x = F.interpolate(x, size=self.img_size, mode='bilinear', align_corners=self.align_corners)

            elif self.num_conv == 4:
                if self.num_upsampe_layer == 4:
                    x = self.conv_0(x)
                    x = self.syncbn_fc_0(x)
                    x = F.relu(x, inplace=True)
                    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=self.align_corners)
                    x = self.conv_1(x)
                    x = self.syncbn_fc_1(x)
                    x = F.relu(x, inplace=True)
                    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=self.align_corners)
                    x = self.conv_2(x)
                    x = self.syncbn_fc_2(x)
                    x = F.relu(x, inplace=True)
                    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=self.align_corners)
                    x = self.conv_3(x)
                    x = self.syncbn_fc_3(x)
                    x = F.relu(x, inplace=True)
                    x = self.conv_4(x)
                    x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=self.align_corners)
        return x


def interpolate_pos_embed(pos_embed, new_size=32):

    if isinstance(pos_embed, torch.nn.Parameter):
        pos_embed = pos_embed.data

    # Ensure shape is [1, N, C]
    if pos_embed.ndim == 2:
        pos_embed = pos_embed.unsqueeze(0)

    assert pos_embed.ndim == 3, f"Expected pos_embed with 3 dims [1, N, C], got {pos_embed.shape}"
    # pos_embed shape: [1, N, C]
    N = pos_embed.shape[1]
    C = pos_embed.shape[2]
    orig_size = int(math.sqrt(N))
    assert orig_size * orig_size == N, f"Invalid original size: got N={N}, sqrt={orig_size}"

    patch_pos_embed = pos_embed.reshape(1, orig_size, orig_size, C).permute(0, 3, 1, 2)  # [1, C, H, W]
    patch_pos_embed = F.interpolate(patch_pos_embed, size=(new_size, new_size), mode='bicubic', align_corners=False)
    patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, new_size * new_size, C)

    return patch_pos_embed

# def interpolate_pos_embed(pos_embed, new_size):  # new_size = (h_tokens, w_tokens)
#     if isinstance(pos_embed, torch.nn.Parameter):
#         pos_embed = pos_embed.data

#     if pos_embed.ndim == 2:
#         pos_embed = pos_embed.unsqueeze(0)  # [1, N, C]

#     assert pos_embed.ndim == 3
#     N = pos_embed.shape[1]
#     C = pos_embed.shape[2]
#     orig_size = int(math.sqrt(N))
#     assert orig_size * orig_size == N, f"Original pos_embed is not square: got {N} tokens"

#     pos_embed = pos_embed.reshape(1, orig_size, orig_size, C).permute(0, 3, 1, 2)  # [1, C, H, W]
#     pos_embed = F.interpolate(pos_embed, size=new_size, mode='bicubic', align_corners=False)
#     pos_embed = pos_embed.permute(0, 2, 3, 1).reshape(1, new_size[0] * new_size[1], C)

#     return pos_embed



class ViTSegmentationModel(nn.Module):
    def __init__(self, vit_backbone, seg_head, args, target_input_size=512):
        super().__init__()
        self.backbone = vit_backbone
        self.seg_head = seg_head

        # Compute new spatial size
        new_size = target_input_size // vit_backbone.patch_size

        # Get original size from buffer
        orig_size = int(vit_backbone.pos_embedding.shape[0] ** 0.5)


        # if args.dataset_name == "CityScapes":                
        #     h_tokens = 512 // vit_backbone.patch_size
        #     w_tokens = 1024 // vit_backbone.patch_size
        #     print(f'h: {h_tokens}, w: {w_tokens}')
        #     interpolated = interpolate_pos_embed(vit_backbone.pos_embedding, (h_tokens, w_tokens))  # (32, 64)
        #     self.register_buffer("pos_embedding", interpolated)

        if new_size != orig_size:
            interpolated = interpolate_pos_embed(vit_backbone.pos_embedding, new_size)
            self.register_buffer("pos_embedding", interpolated)
        else:
            self.register_buffer("pos_embedding", vit_backbone.pos_embedding)

    def forward(self, x):
        x = self.backbone._process_input(x)
        x = x + self.pos_embedding
        x = self.backbone.encoder(x)
        return self.seg_head(x)