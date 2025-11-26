import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import List

from util.misc import NestedTensor

class SimpleViTFPN(nn.Module):
    """A simple FPN for SimpleVisionTransformer that generates multi-scale feature maps.
    It takes a single high-resolution feature map and creates a pyramid.
    """
    def __init__(self, in_channels, out_channels, num_outs=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_outs = num_outs

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        # Top-down pathway: 1x1 convs for lateral connections
        # Assuming the input is the highest resolution feature map (P2 equivalent)
        # We need to generate P3, P4, P5, P6 (if num_outs=4)
        # For simplicity, let's assume we start with P2 and generate P3, P4, P5
        # If num_outs is 4, we need 3 more levels (P3, P4, P5) from P2
        # The input feature map is considered the highest resolution, e.g., P2
        # We will downsample it to create lower resolution features.

        # This FPN will take the single output from SimpleViT (e.g., P2 equivalent)
        # and generate P3, P4, P5, P6 by successive downsampling.
        # This is a simplified FPN, not a typical one with lateral connections from multiple backbone stages.
        # It's more like a Feature Pyramid Network built on a single feature map.

        # Adjusting to generate multiple scales from a single input feature map
        # The input is assumed to be the highest resolution feature map (e.g., P2 from a CNN)
        # For ViT, it's a single feature map, so we'll just downsample it.

        # The DINO framework expects `num_feature_levels` feature maps.
        # We will create `num_feature_levels` feature maps by downsampling the single ViT output.

        self.downsample_convs = nn.ModuleList()
        # The first output is the input itself (after a 1x1 conv if channels differ)
        self.first_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        for i in range(1, num_outs):
            self.downsample_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
            )

    def forward(self, x: NestedTensor) -> List[NestedTensor]:
        # x is a NestedTensor containing the single feature map from SimpleViTWrapper
        src_tensor = x.tensors
        src_mask = x.mask

        # Apply the first 1x1 conv if necessary
        f = self.first_conv(src_tensor)
        
        outs = [NestedTensor(f, src_mask)]
        masks = [src_mask]

        for i in range(self.num_outs - 1):
            f = self.downsample_convs[i](f)
            # Downsample the mask as well
            mask = F.interpolate(masks[-1][None].float(), size=f.shape[-2:]).to(torch.bool)[0]
            outs.append(NestedTensor(f, mask))
            masks.append(mask)
        return outs



