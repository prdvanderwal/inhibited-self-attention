# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Conditional DETR
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Backbone modules.
"""
from collections import OrderedDict
import os
import math

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List


from util.misc import NestedTensor, clean_state_dict, is_main_process

from .position_encoding import build_position_encoding
from .convnext import build_convnext
from .swin_transformer import build_swin_transformer
from .fpn import SimpleViTFPN

from ..backbones.simple_vit import SimpleVisionTransformer




class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_indices: list):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)

        return_layers = {}
        for idx, layer_index in enumerate(return_interm_indices):
            return_layers.update({"layer{}".format(5 - len(return_interm_indices) + idx): "{}".format(layer_index)})

        # if len:
        #     if use_stage1_feature:
        #         return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        #     else:
        #         return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
        # else:
        #     return_layers = {'layer4': "0"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)

        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str,
                 train_backbone: bool,
                 dilation: bool,
                 return_interm_indices:list,
                 batch_norm=FrozenBatchNorm2d,
                 ):
        if name in ['resnet18', 'resnet34', 'resnet50', 'resnet101']:
            backbone = getattr(torchvision.models, name)(
                replace_stride_with_dilation=[False, False, dilation],
                pretrained=is_main_process(), norm_layer=batch_norm)
        else:
            raise NotImplementedError("Why you can get here with name {}".format(name))
        # num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        assert name not in ('resnet18', 'resnet34'), "Only resnet50 and resnet101 are available."
        assert return_interm_indices in [[0,1,2,3], [1,2,3], [3]]
        num_channels_all = [256, 512, 1024, 2048]
        num_channels = num_channels_all[4-len(return_interm_indices):]
        super().__init__(backbone, train_backbone, num_channels, return_interm_indices)


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor, register_grad: bool = False, grad_layer: int = 0):
        # Pass register_grad to the backbone (self[0])
        xs = self[0](tensor_list, register_grad=register_grad, grad_layer=grad_layer)  # <-- ADD register_grad here
        out: List[NestedTensor] = []
        pos = []
        for x in xs:
            out.append(x)
            # position encoding
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


def build_backbone(args):
    """
    Useful args:
        - backbone: backbone name
        - lr_backbone: 
        - dilation
        - return_interm_indices: available: [0,1,2,3], [1,2,3], [3]
        - backbone_freeze_keywords: 
        - use_checkpoint: for swin only for now

    """
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    if not train_backbone:
        raise ValueError("Please set lr_backbone > 0")
    return_interm_indices = args.return_interm_indices
    assert return_interm_indices in [[0,1,2,3], [1,2,3], [3]]
    backbone_freeze_keywords = args.backbone_freeze_keywords
    use_checkpoint = getattr(args, 'use_checkpoint', False)

    if args.backbone in ['resnet50', 'resnet101']:
        backbone = Backbone(args.backbone, train_backbone, args.dilation,   
                                return_interm_indices,   
                                batch_norm=FrozenBatchNorm2d)
        bb_num_channels = backbone.num_channels
    elif args.backbone in ['swin_T_224_1k', 'swin_B_224_22k', 'swin_B_384_22k', 'swin_L_224_22k', 'swin_L_384_22k']:
        pretrain_img_size = int(args.backbone.split('_')[-2])
        backbone = build_swin_transformer(args.backbone, \
                    pretrain_img_size=pretrain_img_size, \
                    out_indices=tuple(return_interm_indices), \
                dilation=args.dilation, use_checkpoint=use_checkpoint)

        # freeze some layers
        if backbone_freeze_keywords is not None:
            for name, parameter in backbone.named_parameters():
                for keyword in backbone_freeze_keywords:
                    if keyword in name:
                        parameter.requires_grad_(False)
                        break
        if "backbone_dir" in args:
            pretrained_dir = args.backbone_dir
            PTDICT = {
                'swin_T_224_1k': 'swin_tiny_patch4_window7_224.pth',
                'swin_B_384_22k': 'swin_base_patch4_window12_384.pth',
                'swin_L_384_22k': 'swin_large_patch4_window12_384_22k.pth',
            }
            pretrainedpath = os.path.join(pretrained_dir, PTDICT[args.backbone])
            checkpoint = torch.load(pretrainedpath, map_location='cpu')['model']
            from collections import OrderedDict
            def key_select_function(keyname):
                if 'head' in keyname:
                    return False
                if args.dilation and 'layers.3' in keyname:
                    return False
                return True
            _tmp_st = OrderedDict({k:v for k, v in clean_state_dict(checkpoint).items() if key_select_function(k)})
            _tmp_st_output = backbone.load_state_dict(_tmp_st, strict=False)
            print(str(_tmp_st_output))
        bb_num_channels = backbone.num_features[4 - len(return_interm_indices):]
    elif args.backbone in ['convnext_xlarge_22k']:
        backbone = build_convnext(modelname=args.backbone, pretrained=True, out_indices=tuple(return_interm_indices),backbone_dir=args.backbone_dir)
        bb_num_channels = backbone.dims[4 - len(return_interm_indices):]
    
    elif args.backbone == 'simple_vit':
        backbone = SimpleVisionTransformer(
            image_size=224,
            patch_size=16,
            num_layers=12,
            num_heads=6,
            hidden_dim=384,
            mlp_dim=384*4,
            inhibition=args.inhibition,
            out_proj_bias=True,
            pool_type=args.pool_type
        )

        # We'll wrap the SimpleViT to return a list of NestedTensor.
        class SimpleViTWrapper(nn.Module):
            def __init__(self, simple_vit_model, fpn_out_channels, num_feature_levels):
                super().__init__()
                self.simple_vit = simple_vit_model
                self.fpn = SimpleViTFPN(simple_vit_model.hidden_dim, fpn_out_channels, num_feature_levels)
                self.num_channels = [fpn_out_channels] * num_feature_levels
                # self.proj_convs = nn.ModuleList([
                #     nn.Conv2d(self.simple_vit.hidden_dim, 256, kernel_size=1) for _ in range(3)
                # ])

            def forward(self, tensor_list: NestedTensor, register_grad: bool = False, grad_layer: int = 0):
                # The encoder_output shape is (B, N, C) where N is num_patches
                # N = h_patches * w_patches
                
                # Get original image dimensions from simple_vit's _process_input
                # The simple_vit's forward method now returns (encoder_output, original_image_shape)
                encoder_output, original_image_shape = self.simple_vit(tensor_list.tensors, register_grad=register_grad)
                
                # Calculate h and w based on the actual number of patches from the encoder output
                # This is crucial for handling non-square inputs or variable input sizes
                num_patches = encoder_output.shape[1] - 1 if self.simple_vit.pool_type == 'tok' else encoder_output.shape[1]

                _,_, h_img, w_img = original_image_shape
                h = h_img // 16
                w = w_img // 16

                if self.simple_vit.pool_type == 'tok':
                    features_spatial = encoder_output[:, 1:, :].permute(0, 2, 1).reshape(encoder_output.shape[0], encoder_output.shape[-1], h, w)
                else:
                    features_spatial = encoder_output.permute(0, 2, 1).reshape(encoder_output.shape[0], encoder_output.shape[-1], h, w)

                # Create a mask for the spatial features
                mask_spatial = F.interpolate(tensor_list.mask[None].float(), size=(h, w)).to(torch.bool)[0]

                # Pass the single feature map through the FPN
                fpn_input = NestedTensor(features_spatial, mask_spatial)
                out = self.fpn(fpn_input)
                return out
            
            # def forward(self, tensor_list: NestedTensor):
            #     # The encoder_output shape is (B, N, C) where N is num_patches
            #     # N = h_patches * w_patches
            #     intermediate_layers = [6, 9, 11]
            #     # Get original image dimensions from simple_vit's _process_input
            #     # The simple_vit's forward method now returns (encoder_output, original_image_shape)
            #     encoder_outputs, original_image_shape = self.simple_vit(tensor_list.tensors, return_intermediates=True, layers_to_return=intermediate_layers)

            #     _,_, h_img, w_img = original_image_shape
            #     h = h_img // 16
            #     w = w_img // 16

            #     B = tensor_list.tensors.shape[0]
            #     # h = w = int((encoder_outputs[0].shape[1] - 1 if self.simple_vit.pool_type == 'tok' else encoder_outputs[0].shape[1]) ** 0.5)
            #     orig_mask = tensor_list.mask  # shape (B, H_img, W_img)

            #     # Create a base spatial mask once (assumes all feature maps have same h, w)
            #     mask_spatial = F.interpolate(orig_mask[None].float(), size=(h, w)).to(torch.bool)[0]

            #     # Instead of features dict, do:
            #     features_list = []
            #     for i, feat in enumerate(encoder_outputs):
            #         if self.simple_vit.pool_type == 'tok':
            #             feat = feat[:, 1:, :]  # Remove CLS
            #         feat = feat.permute(0, 2, 1).reshape(B, -1, h, w)
            #         test_feat = feat
            #         proj_feat = self.proj_convs[i](feat)
            #         features_list.append(NestedTensor(proj_feat, mask_spatial))
            #         # test_fpn = self.fpn(NestedTensor(test_feat,mask_spatial))
                
                
            #     return features_list



        backbone = SimpleViTWrapper(backbone, args.hidden_dim, num_feature_levels=len(return_interm_indices))
        bb_num_channels = backbone.num_channels


    else:
        raise NotImplementedError("Unknown backbone {}".format(args.backbone))
    

    assert len(bb_num_channels) == len(return_interm_indices), f"len(bb_num_channels) {len(bb_num_channels)} != len(return_interm_indices) {len(return_interm_indices)}"


    model = Joiner(backbone, position_embedding)
    model.num_channels = bb_num_channels 
    assert isinstance(bb_num_channels, List), "bb_num_channels is expected to be a List but {}".format(type(bb_num_channels))
    return model







