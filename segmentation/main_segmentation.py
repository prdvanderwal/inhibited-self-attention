# Modified from https://github.com/pytorch/examples/blob/main/imagenet/main.py

import argparse
import os
import math
import random
import shutil
import time
import warnings
from datetime import datetime
from enum import Enum
from collections import OrderedDict
import sys

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
from torch.nn.parallel import DistributedDataParallel as DDP
from socket import gethostname

import ml_collections

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

import torchvision.datasets as datasets
import torchvision.models as models
from torchvision.transforms import v2
from torch.utils.data import Subset

from simple_vit_segmentation import SimpleVisionTransformer
from segmentation_head import *
from dataset import *
from utils import get_param_groups
from eval_utils import *
from ADE_dataset import *
from cityscapes import *
from ImageNetS50 import *

import wandb

# "(...)/python3.10/site-packages/torch/_inductor/compile_fx.py:140: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance."
torch.set_float32_matmul_precision('high')

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('data', metavar='DIR', nargs='?', default='imagenet',
                    help='path to dataset (default: imagenet)')
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--hidden-dim', default=384, type=int, metavar='N',
                    help='Embedding dimension of the ViT (default: 384)')
parser.add_argument('--input-resolution', default=224, type=int, metavar='RES',
                    help='Input resolution, i.e. train/val crop size (default: 224)')
parser.add_argument('--patch-size', default=16, type=int, metavar='PS')
parser.add_argument('--num-layers', default=12, type=int, metavar='N')
parser.add_argument('--num-heads', default=6, type=int, metavar='N')
parser.add_argument('--posemb', default='sincos2d', type=str,
                    choices=['none', 'sincos2d', 'learn'])
parser.add_argument('--mlp-head', action='store_true',
                    help='Use a MLP classification head with one hidden tanh layer '
                         'instead of a single linear layer')
parser.add_argument('--representation-size', default=None, type=int, metavar='N',
                    help='Size of the MLP classification head hidden layer, '
                         "defaults to --hidden-dim. No effect if --mlp-head isn't set")
parser.add_argument('--pool-type', default='gap', type=str, choices=['gap', 'tok'])
parser.add_argument('--register', default=0, type=int, metavar='N',
                    help='Number of registers (additional tokens), see '
                         'https://arxiv.org/abs/2309.16588')
parser.add_argument('--epochs', default=90, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--log-steps', default=200, type=int, metavar='N',
                    help='eval and log every N steps')
parser.add_argument('--start-step', default=0, type=int, metavar='N',
                    help='manual step number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=16, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument("--accum-freq", default=1, type=int,
                    help="Update the model every --acum-freq steps.")
parser.add_argument("--warmup", default=3, type=int,
                    help="Number of epochs to warmup for.")
parser.add_argument('--lr', '--learning-rate', default=1e-3, type=float,
                    metavar='LR', help='maximum learning rate', dest='lr')
parser.add_argument('--decoupled-weight-decay', default=False,
                    action=argparse.BooleanOptionalAction,
                    help='Run weight decay as it is w/o multiplying by LR. '
                         'See https://fabian-sp.github.io/posts/2024/02/decoupling/')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('--torchvision-inception-crop', action='store_true',
                    help="Switch back to torchvision's RandomResizedCrop(), "
                         'which actually improves the model')
parser.add_argument('-p', '--print-freq', default=50, type=int,
                    metavar='N', help='print frequency (default: 100)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='Use multi-processing distributed training to launch '
                         'N processes per node, which has N GPUs. This is the '
                         'fastest way to use PyTorch for either single node or '
                         'multi node data parallel training')
parser.add_argument('--fake-data', action='store_true', help="use fake data to benchmark")
parser.add_argument("--logs", default=None, type=str,
                    help="Where to store logs. Use None to avoid storing logs.")
parser.add_argument('--name', default=None, type=str,
                    help='Optional identifier for the experiment when storing logs. '
                         'Otherwise use current time.')
parser.add_argument("--report-to", default='', type=str,
                    help="Options are ['wandb']")
parser.add_argument("--wandb-notes", default='', type=str,
                    help="Notes if logging with wandb")
parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)
parser.add_argument('--inhibition', action='store_true')
parser.add_argument('--out_proj_bias', action='store_true')
parser.add_argument('--dataset_name', type=str, default='in')
parser.add_argument('--inhibition_vector', action='store_true')
parser.add_argument('--swin', action='store_true')
parser.add_argument('--locality', action='store_true')
parser.add_argument('--deit', action='store_true')
parser.add_argument('--freeze_backbone', action='store_true')
parser.add_argument('--crop_size', type=int, default=512)
parser.add_argument('--seg_head', type=str, choices=['PUP', 'Naive'], default='PUP')
parser.add_argument('--total_steps', type=int, default=80000)
parser.add_argument('--lr_backbone_scale', type=float, default=0.1)
best_miou = 0


# # Add this to your training loop right before the loss calculation
# def analyze_masks(masks, prefix=""):
#     unique_values = torch.unique(masks).cpu().numpy()
#     min_val = masks.min().item()
#     max_val = masks.max().item()
#     value_counts = {}
#     for i in range(min(20, len(unique_values))):
#         val = unique_values[i]
#         count = (masks == val).sum().item()
#         value_counts[int(val)] = count
    
#     print(f"{prefix} Mask stats - min: {min_val}, max: {max_val}, unique values: {len(unique_values)}")
#     print(f"{prefix} Sample value counts: {value_counts}")
    
#     # Check for invalid values
#     invalid_mask = (masks >= 150) & (masks != 255)
#     if invalid_mask.any():
#         print(f"{prefix} WARNING: Found {invalid_mask.sum().item()} invalid pixels!")
#         invalid_values = masks[invalid_mask].unique().cpu().numpy()
#         print(f"{prefix} Invalid values: {invalid_values}")

# # Use in training loop
# analyze_masks(target, "Train")

# # Use in validation loop
# analyze_masks(target, "Val")


class DummySegModel(torch.nn.Module):
    def __init__(self, n_classes=150):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, n_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

def broadcast_object(args, obj, src=0):
    # broadcast a pickle-able python object from rank-0 to all ranks
    if args.horovod:
        return hvd.broadcast_object(obj, root_rank=src)
    else:
        if args.rank == src:
            objects = [obj]
        else:
            objects = [None]
        dist.broadcast_object_list(objects, src=src)
        return objects[0]


mixup = v2.MixUp(alpha=0.2, num_classes=1000)

def collate(batch):
    return torch.utils.data.default_collate(batch)

def setup(rank, world_size):
    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()


def is_primary(args):
    return not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % args.ngpus_per_node == 0)


def weight_decay_param(n, p):
    return (p.ndim >= 2 and n.endswith('weight')) or n.endswith('inhibition_strength') or n.endswith('inhibition_strength_local') or n.endswith('inhibition_strength_global') or n.endswith('locality_scalar')

def main():
    # Parse args
    args = parser.parse_args()

    # Naming for wandb
    date_str = args.name
    args.name = '-'.join([
        date_str,
        f"lr_{args.lr}",
        f"b_{args.batch_size}",
    ])
    args.wandb = 'wandb' in args.report_to

    global best_miou

    # Distributed training settings
    world_size    = int(os.environ["WORLD_SIZE"])
    args.world_size = world_size
    rank          = int(os.environ["SLURM_PROCID"])
    gpus_per_node = int(os.environ["SLURM_GPUS_ON_NODE"])
    assert gpus_per_node == torch.cuda.device_count()
    print(f"Hello from rank {rank} of {world_size} on {gethostname()} where there are" \
          f" {gpus_per_node} allocated GPUs per node.", flush=True)

    setup(rank, world_size)
    if rank == 0: print(f"Group initialized? {dist.is_initialized()}", flush=True)

    local_rank = rank - gpus_per_node * (rank // gpus_per_node)
    torch.cuda.set_device(local_rank)
    print(f"host: {gethostname()}, rank: {rank}, local_rank: {local_rank}")

     # Set seed for reproducability
    if args.seed is not None:
        seed = args.seed + dist.get_rank()
        random.seed(seed)
        torch.manual_seed(seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    

    # if args.dataset_name == "ADE20k" and args.seg_head == "PUP":
    #     assert args.crop_size == 384, "For ADE20k with PUP head, crop_size must be 384."


    # Create model and wrap with DDP
    vit = SimpleVisionTransformer(
        image_size=args.input_resolution,
        patch_size=args.patch_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        hidden_dim=args.hidden_dim,
        mlp_dim=args.hidden_dim * 4,
        posemb=args.posemb,
        pool_type=args.pool_type,
        inhibition=args.inhibition,
        out_proj_bias=args.out_proj_bias,
        inhibition_vector = args.inhibition_vector,
        locality=args.locality
    ).to(local_rank)

    if os.path.isfile(args.resume):
        print("=> loading checkpoint '{}'".format(args.resume))
        if args.gpu is None:
            checkpoint = torch.load(args.resume)
        elif torch.cuda.is_available():
            # Map model to be loaded to specified single gpu.
            loc = 'cuda:{}'.format(args.gpu)
            checkpoint = torch.load(args.resume, map_location=loc)
        if args.deit:
            vit.load_state_dict(checkpoint['model'])
            print("=> loaded checkpoint '{}' (epoch {})"
                .format(args.resume, checkpoint['epoch']))
        else:
            # args.start_step = checkpoint['step']
            best_acc1 = checkpoint['best_acc1']
            if args.gpu is not None:
                # best_acc1 may be from a checkpoint from a different GPU
                best_acc1 = best_acc1.to(args.gpu)

            new_state_dict = OrderedDict()
            for k, v in checkpoint['state_dict'].items():
                name = k[7:] if k.startswith("module.") else k  # remove 'module.' prefix
                new_state_dict[name] = v
            vit.load_state_dict(new_state_dict, strict=False)
            print("=> loaded checkpoint '{}' (step {})"
                .format(args.resume, checkpoint['step']))
    else:
        print("=> no checkpoint found at '{}'".format(args.resume))

    if args.freeze_backbone:
        for param in vit.parameters():
            param.requires_grad = False


        # Print confirmation
        frozen_params = sum(p.numel() for p in vit.parameters() if not p.requires_grad)
        total_params = sum(p.numel() for p in vit.parameters())
        print(f"Backbone frozen: {frozen_params}/{total_params} parameters frozen ({frozen_params/total_params*100:.2f}%)")
    
    if args.dataset_name == 'VOC-SBD':
        args.num_classes = 21
        args.ignore_index = 21
    elif args.dataset_name == 'ADE20k':
        args.num_classes = 150
        args.ignore_index = 255
    elif args.dataset_name == "CityScapes":
        args.num_classes = 19
        args.ignore_index = 255
        args.crop_size = 768
    elif args.dataset_name == "ImageNetS50":
        args.num_classes = 50
        args.ignore_index = 255
        args.crop_size = 512
        print(f'Dataset name: {args.dataset_name}')


    if args.seg_head == 'PUP':
        seg_head = VisionTransformerUpHead(
        img_size=args.crop_size,              # or 384 etc.
        embed_dim=vit.hidden_dim,  # match ViT dim
        num_conv=4,                # 4 convolutions
        num_upsampe_layer=4,
        num_classes=args.num_classes,            # for Pascal VOC
        upsampling_method='bilinear',
        conv3x3_conv1x1=True
        ).to(local_rank)
    elif args.seg_head =='Naive':
        seg_head = VisionTransformerUpHead(
        img_size=512,              
        embed_dim=vit.hidden_dim,  
        num_conv=2,                # This gives you 2 convs in your implementation
        num_upsampe_layer=2,       # 2 upsampling steps
        num_classes=args.num_classes,   
        upsampling_method='bilinear',
        conv3x3_conv1x1=True       # This makes the first conv a 3x3 conv
        ).to(local_rank)

    model = ViTSegmentationModel(vit, seg_head, args=args, target_input_size=args.crop_size).to(local_rank)

    # model = DummySegModel().to(local_rank)
    ddp_model = DDP(model,device_ids=[local_rank], find_unused_parameters=False)

    if args.decoupled_weight_decay:
        print('Using decoupled weight decay')
        args.weight_decay /= args.lr

    param_groups = get_param_groups(ddp_model, args.weight_decay, args.lr, lr_backbone_scale=args.lr_backbone_scale)


    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index).to(local_rank)
    # print(f'ign idx: {ignore_index}')

    optimizer = torch.optim.AdamW(param_groups)

    # transform = SETRStyleTransform(crop_size=512)

    # train_dataset = VOCSegmentationWithTransform(
    #     root=args.data,
    #     year='2012',
    #     image_set='train',
    #     transforms=transform,
    #     download=False
    # )

    # val_transform = ValTransform()
    # val_dataset = VOCSegmentationWithTransform(
    #     root=args.data,
    #     year='2012',
    #     image_set='val',
    #     transforms=val_transform,
    #     download=False
    # )

    # # Sampler for distributed training
    # train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    # val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

    # # Create training loaders. Mixup integrated in the collate function
    # train_loader = torch.utils.data.DataLoader(
    #     train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
    #     num_workers=args.workers, pin_memory=True, sampler=train_sampler,
    #     collate_fn=collate, drop_last=True)

    # val_loader = torch.utils.data.DataLoader(
    #     val_dataset, batch_size=args.batch_size, shuffle=False,
    #     num_workers=args.workers, pin_memory=True, sampler=val_sampler)
    
    # n = len(train_loader.dataset)
    # steps_per_epoch_per_gpu = n // (args.batch_size * world_size)

    total_steps = args.total_steps
    warmup_steps = int(total_steps // 20) # Same as multiplying by 0.05
    args.warmup_steps = warmup_steps

    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: step / warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [warmup_steps])
    # scheduler = None


    if args.dataset_name == 'VOC-SBD':
        train_loader, train_sampler, val_loader, val_sampler, test_loader, test_sampler = create_distributed_dataloaders(root=args.data, args=args)
    elif args.dataset_name == 'ADE20k':
        train_loader, train_sampler, val_loader, val_sampler = create_ade20k_split_dataloaders(root=args.data, args=args)
    elif args.dataset_name == "CityScapes":
        train_loader, train_sampler, val_loader, val_sampler, test_loader, test_sampler = get_cityscapes_loaders(root=args.data, args=args)
    elif args.dataset_name == 'ImageNetS50':
        train_loader, train_sampler, val_loader, val_sampler, test_loader, test_sampler = get_imagenets_loaders(root=args.data, args=args)


    # Initialize logging to WandB for rank 0
    if args.wandb and local_rank==0:
        wandb.login(key="27656ca0b0297d3f09e317d7a47bd97275cc33a1")
        wandb.init(
            project="Negative-Attention",
            name=args.name,
            id=wandb.util.generate_id(),
            tags=args.wandb_tags,
            resume='auto',
            config=vars(args),
        )
        # params_file = os.path.join(args.logs, args.name, "params.txt")
        # wandb.save(params_file)

    # Start training loop
    train(train_loader, val_loader, args.start_step, total_steps, ddp_model, criterion, optimizer, scheduler, local_rank, args)

    # test_miou = validate(test_loader, model, criterion, args.step, rank, args)

    if local_rank ==0:
        wandb.finish()
        sys.exit(0)


def train(train_loader, val_loader, start_step, total_steps, model, criterion, optimizer, scheduler, rank, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    miou_meter = ConfusionMatrixMeter(args=args, num_classes=args.num_classes, device=rank, ignore_index=args.ignore_index)
    progress = ProgressMeter(
        total_steps,
        [batch_time, data_time, losses, miou_meter])

    # switch to train mode
    model.train()
    end = time.time()
    best_miou = 0.0

    def infinite_loader():
        while True:
            yield from train_loader


    avg_ig = []
    for step, (images, target) in zip(range(start_step + 1, total_steps + 1), infinite_loader()):
        args.step = step
        # measure data loading time
        data_time.update(time.time() - end)

        # move data to the same device as model
        images = images.to(rank, non_blocking=True)
        target = target.to(rank, non_blocking=True)
        step_loss = 0.0

        for img, trt in zip(images.chunk(args.accum_freq), target.chunk(args.accum_freq)):

            output = model(img)

            # print(f'output shape: {output.shape}')
            # print(f'target shape: {trt.shape}')

            # valid_pixels = (trt[0] != 255).sum().item()
            # print(f"Valid pixels: {valid_pixels}")
            loss = criterion(output, trt)

            step_loss += loss.item()
            preds = torch.argmax(output, dim=1)

            # print("Predicted classes:", torch.unique(pred))
            # print("True classes:", torch.unique(trt))

            miou_meter.update(preds, trt)

            # compute gradient
            (loss / args.accum_freq).backward()

        step_loss /= args.accum_freq
        losses.update(step_loss, images.size(0))
        

        # do SGD step
        l2_grads = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        optimizer.zero_grad()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        miou = miou_meter.compute_miou()

        if step % args.print_freq == 0:
            progress.display(step)
            if args.wandb and rank==0:

                with torch.no_grad():
                    l2_params = sum(p.square().sum().item() for _, p in model.named_parameters())

                samples_per_second_per_gpu = args.batch_size / batch_time.val
                samples_per_second = samples_per_second_per_gpu * args.world_size
                log_data = {
                        "train/loss": step_loss,
                        "train/miou": miou,
                        "data_time": data_time.val,
                        "batch_time": batch_time.val,
                        "samples_per_second": samples_per_second,
                        "samples_per_second_per_gpu": samples_per_second_per_gpu,
                        "lr": scheduler.get_last_lr()[0],
                        "l2_grads": l2_grads.item(),
                        "l2_params": math.sqrt(l2_params),
                        # **{f"inhb/inhb_strength_layer_{i + 1}": layer.self_attention.inhibition_strength.item() \
                        #      if layer.self_attention.inhibition_strength is not None \
                        #         else 0 for i, layer in enumerate(model.module.encoder.layers)}

                    }
                wandb.log(log_data, step=step)

        # Corrected the logging of inhibition strength gradients
                    # **{f"inhb/inhb_strength_grad_layer_{i + 1}": layer.self_attention.inhibition_strength_grad.item() 
                    # if layer.self_attention.inhibition_strength_grad is not None 
                    # else 0 for i, layer in enumerate(model.module.encoder.layers)},
                    # Corrected the logging of inhibition strengths


        if (step % args.log_steps == 0 or step == total_steps):

            
            # dist.barrier() # synchronize before eval
            
            # if rank==0:

            miou1 = validate(val_loader, model, criterion, step, rank, args)


            # remember best acc@1 and save checkpoint
            is_best = miou1 > best_miou
            best_miou = max(miou1, best_miou)

            if rank==0:
                checkpoint_dir = wandb.run.dir
                save_checkpoint({
                    'step': step,
                    'state_dict': model.state_dict(),
                    'best_miou': best_miou,
                    'optimizer' : optimizer.state_dict(),
                    'scheduler' : scheduler.state_dict()
                }, is_best, checkpoint_dir)

        scheduler.step()

def get_masks_and_imgs(loader, model, rank, output_dir="debug_outputs", ignore_index=255):
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    with torch.no_grad():
        torch.cuda.empty_cache()
        for i, (images, target) in enumerate(loader):
            images = images.to(rank, non_blocking=True)
            target = target.to(rank, non_blocking=True)

            output = model(images)  # [B, C, H, W]
            pred = torch.argmax(output, dim=1)  # [B, H, W]

            for j in range(images.size(0)):
                # Get individual items
                img = images[j].cpu()
                gt_mask = target[j].cpu()
                pred_mask = pred[j].cpu()

                # Unnormalize image
                img = TF.normalize(img,
                                   mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                                   std=[1 / 0.229, 1 / 0.224, 1 / 0.225])
                img = TF.to_pil_image(img)

                # Save images
                filename = f"{i:04d}_{j:02d}"
                img.save(os.path.join(output_dir, f"{filename}_image.png"))

                gt_mask_pil = Image.fromarray(gt_mask.numpy().astype(np.uint8))
                gt_mask_pil.save(os.path.join(output_dir, f"{filename}_gt.png"))

                pred_mask_pil = Image.fromarray(pred_mask.numpy().astype(np.uint8))
                pred_mask_pil.save(os.path.join(output_dir, f"{filename}_pred.png"))

    print(f"Saved debug images to: {output_dir}")


# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# import torchvision.transforms.functional as TF
# import numpy as np
# import os

# COLORMAP = np.array([
#     [120, 120, 120], [180, 120, 120], [6, 230, 230],
#     [80, 50, 50], [4, 200, 3]
# ], dtype=np.uint8)

# def decode_mask(mask, colormap):
#     rgb_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
#     for val in np.unique(mask):
#         if val != 255:
#             rgb_mask[mask == val] = colormap[val % len(colormap)]
#     return rgb_mask

# def save_with_colorbar(img, mask, filename, output_dir, title):
#     rgb_mask = decode_mask(mask, COLORMAP)
    
#     fig, ax = plt.subplots(1, 2, figsize=(10, 5))
#     ax[0].imshow(img)
#     ax[0].axis('off')
#     ax[0].set_title("Input Image")

#     ax[1].imshow(rgb_mask)
#     ax[1].axis('off')
#     ax[1].set_title(title)

#     # Build legend
#     handles = []
#     for val in np.unique(mask):
#         if val != 255:
#             color = COLORMAP[val % len(COLORMAP)] / 255
#             handles.append(mpatches.Patch(color=color, label=f"Class {val}"))

#     fig.legend(handles, [h.get_label() for h in handles],
#                loc='center right', bbox_to_anchor=(1.15, 0.5))

#     plt.tight_layout()
#     plt.savefig(os.path.join(output_dir, f"{filename}_{title.lower().replace(' ', '_')}.png"))
#     plt.close()


def validate(val_loader, model, criterion, step, rank, args):

    def run_validate(loader, base_progress=0):
        with torch.no_grad():
            torch.cuda.empty_cache()
            end = time.time()
            valid_classes = set()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i
                # move data to the same device as model
                images = images.to(rank, non_blocking=True)
                target = target.to(rank, non_blocking=True)
                for img, trt in zip(images.chunk(args.accum_freq), target.chunk(args.accum_freq)):
                    # compute output
                    output = model(img)
                    loss = criterion(output, trt)

                    preds = torch.argmax(output, dim=1)  # B x H x W

                    # for cls in torch.unique(preds):
                    #     if cls.item() != 255:
                    #         valid_classes.add(cls.item())
                    # for cls in torch.unique(trt):
                    #     if cls.item() != 255:
                    #         valid_classes.add(cls.item())

                    # print("Pred unique values:", torch.unique(preds))
                    # unique_vals = torch.unique(trt)
                    # print(f"Mask unique values: {unique_vals.cpu().tolist()}")

                    # # Overlay masks
                    # overlay = (preds == trt) & (trt != 255)
                    # correct_pixel_ratio = overlay.sum() / (trt != 255).sum()
                    # print("Pixel accuracy (excl. ignore):", correct_pixel_ratio.item())

                    miou_meter.update(preds, trt)
                    losses.update(loss.item(), img.size(0))
                            
                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()

                if i % args.print_freq == 0:
                    progress.display(i)
            
            # from sklearn.metrics import confusion_matrix
            # iou_per_class = []
            # valid_classes = sorted(valid_classes)
            # for c in valid_classes:
            #     pred_c = (preds == c)
            #     mask_c = (trt == c)
            #     intersection = (pred_c & mask_c).sum().item()
            #     union = (pred_c | mask_c).sum().item()
            #     iou = intersection / union if union > 0 else float('nan')
            #     iou_per_class.append((c, iou))
            # print(iou_per_class)
    

    num_classes = args.num_classes  # for Pascal VOC21
    miou_meter = ConfusionMatrixMeter(args=args, num_classes=num_classes, device=rank, ignore_index=args.ignore_index)
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    progress = ProgressMeter(
            len(val_loader),
            [batch_time, miou_meter, losses],
            prefix='Val: ')

    # switch to evaluate mode
    model.eval()

    run_validate(val_loader)

    # get_masks_and_imgs(val_loader, model, rank)

    miou_meter.all_reduce()

    if (len(val_loader.sampler) * args.world_size < len(val_loader.dataset)):
        aux_val_dataset = Subset(val_loader.dataset,
                                 range(len(val_loader.sampler) * args.world_size, len(val_loader.dataset)))
        aux_val_loader = torch.utils.data.DataLoader(
            aux_val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        run_validate(aux_val_loader, len(val_loader))

    progress.display_summary()

    miou = miou_meter.compute_miou()
    if args.wandb and rank==0:
        log_data = {
            'val/loss': losses.avg,
            'val/mIoU': miou,
        }
        wandb.log(log_data, step=step)
    
    return miou


def save_checkpoint(state, is_best, path, filename='checkpoint.pth.tar'):
    filename = os.path.join(path, filename)
    torch.save(state, filename)

    wandb.save(filename)

    # if is_best:
    #     shutil.copyfile(filename, os.path.join(path, 'model_best.pth.tar'))
    if is_best:
        best_filepath = os.path.join(path, 'model_best.pth.tar')
        torch.save(state, best_filepath)
        wandb.save(best_filepath)  # Log the best model separately if needed

class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))
        
    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'

def accuracy(output, target, topk=(1,), class_prob=False):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        # with e.g. MixUp target is now given by probabilities for each class so we need to convert to class indices
        if class_prob:
            _, target = target.topk(1, 1, True, True)
            target = target.squeeze(dim=1)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(1.0 / batch_size))
        return res


if __name__ == '__main__':
    main()