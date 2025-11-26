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
from imagenet_w import AddWatermark

from timm.models import create_model

import torch
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassAccuracy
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
import torch.nn.functional as F
from tqdm import tqdm

import deit

import ml_collections

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None


import json
import torchvision.datasets as datasets
import torchvision.models as models
from torchvision.transforms import v2
from torch.utils.data import Subset

from simple_vit import SimpleVisionTransformer
from transforms import TFInceptionCrop, RandAugment17
from swin_transformer import SwinTransformerV2

import wandb

from project.dsets import get_dataset, get_c_dataset, get_r_dataset, get_c_bar_dataset, ImageNetD

# "(...)/python3.10/site-packages/torch/_inductor/compile_fx.py:140: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance."
torch.set_float32_matmul_precision('high')

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('data', metavar='DIR', nargs='?', default='imagenet',
                    help='path to dataset (default: imagenet)')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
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
parser.add_argument('--log-steps', default=2500, type=int, metavar='N',
                    help='eval and log every N steps')
parser.add_argument('--start-step', default=0, type=int, metavar='N',
                    help='manual step number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=128, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument("--accum-freq", default=1, type=int,
                    help="Update the model every --acum-freq steps.")
parser.add_argument("--warmup", default=10000, type=int,
                    help="Number of steps to warmup for.")
parser.add_argument('--lr', '--learning-rate', default=1e-3, type=float,
                    metavar='LR', help='maximum learning rate', dest='lr')
parser.add_argument('--decoupled-weight-decay', default=True,
                    action=argparse.BooleanOptionalAction,
                    help='Run weight decay as it is w/o multiplying by LR. '
                         'See https://fabian-sp.github.io/posts/2024/02/decoupling/')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('--torchvision-inception-crop', action='store_true',
                    help="Switch back to torchvision's RandomResizedCrop(), "
                         'which actually improves the model')
parser.add_argument('-p', '--print-freq', default=100, type=int,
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
parser.add_argument("--logs", default="./logs/", type=str,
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
parser.add_argument('--r_dataset', action='store_true')
parser.add_argument('--num_classes', type=int, default=1000)
parser.add_argument('--c_bar', action='store_true')
parser.add_argument('--dataset_name', type=str, default='in')
parser.add_argument('--inhibition_vector', action='store_true')
parser.add_argument('--swin', action='store_true')
parser.add_argument('--locality', action='store_true')
parser.add_argument('--imagenet_w', action='store_true')
parser.add_argument('--imagenet_d', action='store_true')
parser.add_argument('--deit', action='store_true')
parser.add_argument('--model', type=str, default='')
parser.add_argument('--resume_paths', nargs='+', type=str)
parser.add_argument('--multiple_seeds', nargs='+', type=int)
best_acc1 = 0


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
    return mixup(*torch.utils.data.default_collate(batch))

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
    args = parser.parse_args()

    if not args.mlp_head:
        args.representation_size = None
    elif args.representation_size is None:
        args.representation_size = args.hidden_dim

    date_str = args.name
    args.name = '-'.join([
        date_str,
        f"lr_{args.lr}",
        f"b_{args.batch_size}",
    ])

    log_base_path = os.path.join(args.logs, args.name)
    args.checkpoint_path = os.path.join(log_base_path, "checkpoints")
    os.makedirs(args.checkpoint_path, exist_ok=True)
    args.wandb = 'wandb' in args.report_to

    global best_acc1

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # world_size    = int(os.environ["WORLD_SIZE"])
    # args.world_size = world_size
    # rank          = int(os.environ["SLURM_PROCID"])
    gpus_per_node = world_size
    assert gpus_per_node == torch.cuda.device_count()
    print(f"Hello from rank {rank} of {world_size} on {gethostname()} where there are" \
          f" {gpus_per_node} allocated GPUs per node.", flush=True)

    setup(rank, world_size)
    if rank == 0: print(f"Group initialized? {dist.is_initialized()}", flush=True)

    local_rank = rank - gpus_per_node * (rank // gpus_per_node)
    torch.cuda.set_device(local_rank)
    print(f"host: {gethostname()}, rank: {rank}, local_rank: {local_rank}")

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

    for path_idx in range(len(args.resume_paths)):
        
        run_seed = args.multiple_seeds[path_idx]
        args.run_seed = run_seed
        if args.seed is not None:
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            cudnn.deterministic = True
            cudnn.benchmark = False
            warnings.warn('You have chosen to seed training. '
                        'This will turn on the CUDNN deterministic setting, '
                        'which can slow down your training considerably! '
                        'You may see unexpected behavior when restarting '
                        'from checkpoints.')

        # create model
        if args.swin:
            model = SwinTransformerV2(
                img_size=args.input_resolution,
                inhibition=args.inhibition
            ).to(local_rank)
        elif args.deit:
            model = create_model(
                args.model,
                pretrained=False,
                num_classes=args.num_classes,
                drop_block_rate=None,
                img_size=args.input_resolution
            ).to(local_rank)
        else:
            model = SimpleVisionTransformer(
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
                num_classes=args.num_classes,
                inhibition_vector = args.inhibition_vector,
                locality=args.locality
            ).to(local_rank)


        # optionally resume from a checkpoint
        if args.resume_paths[path_idx]:
            if os.path.isfile(args.resume_paths[path_idx]):
                print("=> loading checkpoint '{}'".format(args.resume_paths[path_idx]))
                if args.gpu is None:
                    checkpoint = torch.load(args.resume_paths[path_idx])
                elif torch.cuda.is_available():
                    # Map model to be loaded to specified single gpu.
                    loc = 'cuda:{}'.format(args.gpu)
                    checkpoint = torch.load(args.resume_paths[path_idx], map_location=loc)
                if args.deit:
                    model.load_state_dict(checkpoint['model'])
                    print("=> loaded checkpoint '{}' (epoch {})"
                        .format(args.resume_paths[path_idx], checkpoint['epoch']))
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
                    model.load_state_dict(new_state_dict)
                    print("=> loaded checkpoint '{}' (step {})"
                        .format(args.resume_paths[path_idx], checkpoint['step']))
            else:
                print("=> no checkpoint found at '{}'".format(args.resume_paths[path_idx]))

        ddp_model = DDP(model,device_ids=[local_rank])

        wd_params = [p for n, p in ddp_model.named_parameters() if weight_decay_param(n, p) and p.requires_grad]
        non_wd_params = [p for n, p in ddp_model.named_parameters() if not weight_decay_param(n, p) and p.requires_grad]


        if args.decoupled_weight_decay:
            args.weight_decay /= args.lr
        criterion = nn.CrossEntropyLoss().to(local_rank)
        optimizer = torch.optim.AdamW(
            [
                {"params": wd_params, "weight_decay": args.weight_decay},
                {"params": non_wd_params, "weight_decay": 0.},
            ],
            lr=args.lr,
        )

    
        value_range = v2.Normalize(
            mean = [0.485, 0.456, 0.406],
            std = [0.229, 0.224, 0.225])

        cutout_const = 40
        translate_const = 100
        MAX_LEVEL = 10

        translate_magnitude = lambda num_bins, _h, _w: torch.linspace(0.0, translate_const, num_bins)
        shear_magnitude = lambda num_bins, _h, _w: torch.linspace(0.0, 0.3, num_bins)
        enhance_magnitude = lambda num_bins, _h, _w: torch.linspace(0, 0.9, num_bins)  # It was -0.9, 0.9 but negative magnitude results in the opposite effect.

        RandAugment17._AUGMENTATION_SPACE = {
            "TranslateX": (translate_magnitude, True),
            "TranslateY": (translate_magnitude, True),
            "ShearX": (shear_magnitude, True),
            "ShearY": (shear_magnitude, True),
            "Rotate": (lambda num_bins, height, width: torch.linspace(0.0, 30.0, num_bins), True),
            "Brightness": (enhance_magnitude, False),
            "Color": (enhance_magnitude, False),
            "Contrast": (enhance_magnitude, False),
            "Sharpness": (enhance_magnitude, False),
            "Posterize": (  # Unchanged
                lambda num_bins, height, width: (8 - (torch.arange(num_bins) / ((num_bins - 1) / 4))).round().int(),
                False,
            ),
            "Solarize": (lambda num_bins, height, width: torch.linspace(1.0, 0.0, num_bins), False),  # Unchanged
            "AutoContrast": (lambda num_bins, height, width: None, False),  # Unchanged
            "Equalize": (lambda num_bins, height, width: None, False),  # Unchanged
            "Invert": (lambda num_bins, height, width: None, False),  # "New" (equivalent to MAX_LEVEL Solarize)
            "SolarizeAdd": (lambda num_bins, height, width: torch.linspace(0., 110., num_bins), False),  # New
            "Cutout": (lambda num_bins, height, width: torch.linspace(0., float(cutout_const), num_bins), False),  # New
        }
        randaug = RandAugment17(2, 10, num_magnitude_bins=MAX_LEVEL + 1, fill=[128] * 3)
        inception_crop = v2.RandomResizedCrop if args.torchvision_inception_crop else TFInceptionCrop

        train_transform = v2.Compose([
                v2.ToImage(),
                inception_crop(args.input_resolution, scale=(0.05, 1.0)),
                v2.RandomHorizontalFlip(),
                randaug,
                v2.ToDtype(torch.float32, scale=True),
                value_range,
            ])
        
        test_transform = v2.Compose([
                v2.ToImage(),
                v2.Resize(256),
                v2.CenterCrop(args.input_resolution),
                v2.ToDtype(torch.float32, scale=True),
                value_range,
            ])
        
        if args.imagenet_w:
            imagenet_w_test_transform = v2.Compose([
                v2.ToImage(),
                v2.Resize(256),
                v2.CenterCrop(args.input_resolution),
                v2.ToDtype(torch.float32, scale=True),
                AddWatermark(args.input_resolution),
                value_range,
            ])


        config = ml_collections.ConfigDict()
        config.seed = args.seed
        dataset_class = get_dataset(args.dataset_name)
        train_dataset = dataset_class(root=args.data, train=True,
                                        transform=train_transform)
        
        img_sz = dataset_class.image_size
        num_classes = dataset_class.num_classes
        print(f'num classes {num_classes}')

        val_dataset = dataset_class(root=args.data, train=False, transform=test_transform)

        n = len(train_dataset)
        total_steps = round(n * args.epochs / args.batch_size)

        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
            num_workers=args.workers, pin_memory=True, sampler=train_sampler,
            collate_fn=collate, drop_last=True)

        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=val_sampler)

        warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: step / args.warmup)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - args.warmup)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [args.warmup])


        # clean_acc = validate(val_loader, ddp_model, criterion, args.start_step, rank, args)


        if not args.r_dataset and not args.imagenet_w and not args.imagenet_d:
            print('Processing IN-C validation set')
            # r_eval(args,ddp_model, val_loader, criterion, rank, local_rank, test_transform, world_size)
            c_eval(args,ddp_model, val_loader, criterion, rank, local_rank, test_transform, world_size, is_c_bar=args.c_bar)
        elif args.imagenet_d:       
            subset_list = ['background', 'texture', 'material']
            d_results = {}
            # d_results['IN-1k'] = validate(val_loader, ddp_model, criterion, args.start_step, rank, args)
            for subset in subset_list:
                imagenet_d_dataset = ImageNetD(root=args.data, subset=subset, transform=test_transform)
                imagenet_d_sampler = torch.utils.data.distributed.DistributedSampler(imagenet_d_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
                imagenet_d_loader = torch.utils.data.DataLoader(imagenet_d_dataset, batch_size=args.batch_size, shuffle=False,
                                                            num_workers=args.workers, pin_memory=True, sampler=imagenet_d_sampler)
                
                d_results[subset] = validate(imagenet_d_loader, ddp_model, criterion, args.start_step, rank, args, corrupt=True)

            if local_rank == 0:
                my_table = wandb.Table(columns=["IN-1k acc.", "IN-D background","IN-D texture","IN-D material"])

                my_table.add_data( d_results['IN-1k'],  d_results['background'], d_results['texture'], d_results['material'])
                wandb.log({'Results table': my_table})

        elif args.imagenet_w:

            imagenet_w_dataset = dataset_class(root=args.data, train=False, transform=imagenet_w_test_transform)
            imagenet_w_sampler = torch.utils.data.distributed.DistributedSampler(imagenet_w_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            imagenet_w_loader = torch.utils.data.DataLoader(imagenet_w_dataset, batch_size=args.batch_size, shuffle=False,
                                                            num_workers=args.workers, pin_memory=True, sampler=imagenet_w_sampler)
        
            my_table = wandb.Table(columns=["IN-1k acc.", "P(carton)","IN-W Gap", "Delta P(carton)", "Carton Gap", "Delta P(carton | carton)"])

            carton_class_index = 478  # Replace with the actual class index

            (in_1k_acc,in_1k_p_carton,in_1k_carton_acc,in_1k_p_carton_cond_carton) = w_eval(val_loader, ddp_model, rank, carton_class_index, use_amp=False)
            
            (in_w_acc,in_w_p_carton,in_w_carton_acc,in_w_p_carton_cond_carton)= w_eval(imagenet_w_loader, ddp_model, rank, 
                                                                                carton_class_index, use_amp=False)

            in_w_gap = in_w_acc - in_1k_acc
            carton_gap = in_w_carton_acc - in_1k_carton_acc
            delta_p_carton = in_w_p_carton - in_1k_p_carton
            delta_p_carton_cond_carton = (in_w_p_carton_cond_carton - in_1k_p_carton_cond_carton)

            if local_rank ==0:
                my_table.add_data(in_1k_acc, in_1k_p_carton, in_w_gap, delta_p_carton, carton_gap, delta_p_carton_cond_carton)
                wandb.log({f'Results table W seed {args.multiple_seeds[path_idx]}': my_table})
        elif args.r_dataset:
            print('Processing ImageNet-R')

            my_table = wandb.Table(columns=["ImageNet-R top-1 acc.", "ImageNet-R top-5 acc." ])

            r_dataset_class = get_r_dataset('in200')
            r_s_dst = r_dataset_class(root=args.data, transform=test_transform)
            r_sampler = torch.utils.data.distributed.DistributedSampler(r_s_dst, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            r_s_loader = torch.utils.data.DataLoader(r_s_dst, batch_size=args.batch_size, shuffle=False, 
            num_workers=args.workers, pin_memory=True, sampler=r_sampler)

            r_acc_1, r_acc_5 = r_eval_v2(r_s_loader, ddp_model, rank)

            if local_rank ==0:
                my_table.add_data(r_acc_1, r_acc_5)
                wandb.log({f'Results table seed {args.multiple_seeds[path_idx]}': my_table})
        
        else:
            # continue
            r_eval(args,ddp_model, val_loader, criterion, rank, local_rank, test_transform, world_size)

            
    
        # Synchronize all ranks before finishing wandb
        dist.barrier()
        
    if local_rank == 0:
        wandb.finish()


def validate(val_loader, model, criterion, step, rank, args, corrupt=False):

    def run_validate(loader, base_progress=0):
        with torch.no_grad():
            torch.cuda.empty_cache()
            end = time.time()
            for i, (images, target) in enumerate(loader):
                i = base_progress + i
                # move data to the same device as model
                images = images.to(rank, non_blocking=True)
                target = target.to(rank, non_blocking=True)
                for img, trt in zip(images.chunk(args.accum_freq), target.chunk(args.accum_freq)):
                    # compute output
                    output = model(img)
                    loss = criterion(output, trt)
                    
                    # measure accuracy and record loss
                    acc1, acc5 = accuracy(output, trt, topk=(1, 5))
                    losses.update(loss.item(), img.size(0))
                    top1.update(acc1[0].item(), img.size(0))
                    top5.update(acc5[0].item(), img.size(0))
                    # confusion_matrix.update(output,trt)
                    
                # measure elapsed time
                batch_time.update(time.time() - end)
                end = time.time()

                if i % args.print_freq == 0:
                    progress.display(i)

    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    losses = AverageMeter('Loss', ':.4e', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses, top1, top5],
        prefix='Test: ')
    
    # if args.
    # confusion_matrix = MulticlassConfusionMatrix(num_classes=200).to(rank)

    # switch to evaluate mode
    model.eval()

    run_validate(val_loader)
    top1.all_reduce()
    top5.all_reduce()
    # cm_tensor = confusion_matrix.compute().to(rank)  # Compute confusion matrix tensor on this GPU
    # dist.all_reduce(cm_tensor, op=dist.ReduceOp.SUM)  # Aggregate across GPUs
    # cm = cm_tensor.cpu().numpy()

    if (len(val_loader.sampler) * args.world_size < len(val_loader.dataset)):
        aux_val_dataset = Subset(val_loader.dataset,
                                 range(len(val_loader.sampler) * args.world_size, len(val_loader.dataset)))
        aux_val_loader = torch.utils.data.DataLoader(
            aux_val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        run_validate(aux_val_loader, len(val_loader))

    progress.display_summary()

    if args.wandb and rank==0 and not corrupt:
        print(f'Loss for seed {args.run_seed}: {losses.avg}')
        log_data = {
            f'val/loss_{args.run_seed}': losses.avg,
            f'val/acc@1_{args.run_seed}': top1.avg,
            f'val/acc@5_{args.run_seed}': top5.avg,
        }
        wandb.log(log_data, step=step)

    # if rank == 0:
    #     import matplotlib.pyplot as plt
    #     import seaborn as sns

    #     plt.figure(figsize=(20, 20))
    #     sns.heatmap(cm, xticklabels=range(200), yticklabels=range(200), cmap="viridis", annot=False, fmt='g', square=True,
    #                 vmin=0, vmax=140)
    #     plt.xticks(fontsize=6)
    #     plt.yticks(fontsize=6)
    #     plt.xlabel('Predicted', fontsize=12)
    #     plt.ylabel('True', fontsize=12)
    #     plt.title(f'Confusion Matrix ImageNet-200 (R:{str(corrupt)})', fontsize=20)
        
    #     # Save and log to WandB if desired
    #     svg_path = f"confusion_matrix_R:{str(corrupt)}.png"
    #     plt.tight_layout()
    #     plt.savefig(svg_path, format="png")
    #     plt.close()
        
    #     # Log the confusion matrix to WandB
    #     if args.wandb:
    #         wandb.log({f"ImageNet-200_R:{str(corrupt)}": wandb.Image(svg_path, caption=f'Seed: 32')})


    return top1.avg

def d_eval(loader, model, rank, use_amp=False):
    """
    Evaluate metrics in DDP context.

    Args:
        loader (DataLoader): Validation DataLoader.
        model (torch.nn.Module): Model to evaluate.
        rank (int): Current process rank.
        carton_class_index (int): Index of the "carton" class.
        use_amp (bool): Use automatic mixed precision (default: False).

    Returns:
        acc (float): Overall accuracy.
        p_carton (float): Average probability of "carton" class.
        carton_acc (float): Accuracy for "carton" class.
        p_carton_cond_carton (float): Conditional probability of "carton" class when it is the ground truth.
    """
    model.eval()

    total_pred = []
    total_label = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(rank, non_blocking=True)
            targets = targets.to(rank, non_blocking=True)


            outputs = model(images)


            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1) 

            total_label.append(targets)
            total_pred.append(preds)

    # Concatenate across all batches
    total_pred = torch.cat(total_pred).to(rank)
    total_label = torch.cat(total_label).to(rank)

    # Compute metrics on GPU
    acc = (total_pred == total_label).float().mean().to(rank)

    # Reduce across all GPUs
    for metric in [acc]:
        dist.all_reduce(metric, op=dist.ReduceOp.SUM)
        metric /= dist.get_world_size()  # Average across all processes


    return acc.item()


def w_eval(loader, model, rank, carton_class_index, use_amp=False):
    """
    Evaluate metrics in DDP context.

    Args:
        loader (DataLoader): Validation DataLoader.
        model (torch.nn.Module): Model to evaluate.
        rank (int): Current process rank.
        carton_class_index (int): Index of the "carton" class.
        use_amp (bool): Use automatic mixed precision (default: False).

    Returns:
        acc (float): Overall accuracy.
        p_carton (float): Average probability of "carton" class.
        carton_acc (float): Accuracy for "carton" class.
        p_carton_cond_carton (float): Conditional probability of "carton" class when it is the ground truth.
    """
    model.eval()

    total_pred = []
    total_label = []
    total_carton_prob = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(rank, non_blocking=True)
            targets = targets.to(rank, non_blocking=True)


            outputs = model(images)

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1) 

            carton_prob = probs[:, carton_class_index]
            total_pred.append(preds)
            total_label.append(targets)
            total_carton_prob.append(carton_prob)

    # Concatenate across all batches
    total_pred = torch.cat(total_pred).to(rank)
    total_label = torch.cat(total_label).to(rank)
    total_carton_prob = torch.cat(total_carton_prob).to(rank)

    # Compute metrics on GPU
    acc = (total_pred == total_label).float().mean().to(rank)
    carton_class_mask = total_label == carton_class_index
    carton_acc = (total_pred[carton_class_mask] == carton_class_index).float().mean()
    p_carton = total_carton_prob.mean()
    p_carton_cond_carton = total_carton_prob[carton_class_mask].mean()

    # Reduce across all GPUs
    for metric in [acc, carton_acc, p_carton, p_carton_cond_carton]:
        dist.all_reduce(metric, op=dist.ReduceOp.SUM)
        metric /= dist.get_world_size()  # Average across all processes


    return acc.item(), p_carton.item(), carton_acc.item(), p_carton_cond_carton.item()



def gather_tensor(tensor, rank):
    """
    Gathers a tensor from all DDP processes.

    Args:
        tensor (torch.Tensor): Local tensor to gather.
        rank (int): Current process rank.

    Returns:
        torch.Tensor: Concatenated tensor across all processes.
    """
    tensors_gather = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(tensors_gather, tensor)
    return torch.cat(tensors_gather, dim=0)



def c_eval(args, model, val_loader, criterion, rank, local_rank, test_transform, world_size, is_c_bar=False):
     # Begin eval
    test_accs = {}
    
    my_table = wandb.Table(columns=["corruption", "severity", "accuracy"])
    second_table = wandb.Table(columns=["corruption", "accuracy"])

    clean_acc = validate(val_loader, model, criterion, args.start_step, rank, args)

    if local_rank ==0:
        my_table.add_data("clean", 0, clean_acc)
        test_accs['clean'] = {0: clean_acc}

    if is_c_bar:
        c_dataset_class = get_c_bar_dataset(args.dataset_name)
    else:
        c_dataset_class = get_c_dataset(args.dataset_name)

    severities = (1,2,3,4,5)

    for corruption in c_dataset_class.corruptions:
        for severity in severities:
            c_s_dst = c_dataset_class(
                args.data, transform=test_transform, severity=severity, corruption=corruption
            )
            corrupt_sampler = torch.utils.data.distributed.DistributedSampler(c_s_dst, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

            c_s_loader = torch.utils.data.DataLoader(
                            c_s_dst, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, sampler=corrupt_sampler)
            
            corrupt_acc = validate(c_s_loader, model, criterion, args.start_step, rank, args, corrupt=True)

            if local_rank == 0:
                my_table.add_data(corruption, severity, corrupt_acc)
                test_accs[corruption] = test_accs.get(corruption, {})
                test_accs[corruption][severity] = corrupt_acc
    
    if local_rank == 0:
        wandb.log({f'corruption_table_{args.run_seed}': my_table})
        second_table.add_data('clean', clean_acc)

    for corruption in test_accs.keys():
        if corruption != 'clean:':
            corr_acc = sum([acc for acc in test_accs[corruption].values()]) / len(test_accs[corruption])
            second_table.add_data(corruption, corr_acc)

    if local_rank == 0:
        wandb.log({f'Corruption_acc_table_{args.run_seed}': second_table})

        avg_test_acc = sum(
                [
                    sum([acc for acc in test_accs[corruption].values()]) / len(test_accs[corruption])
                    for corruption in test_accs if corruption != 'clean'
                ]
            ) / (len(test_accs) - 1)
        wandb.log({'corr_acc': avg_test_acc})
    return


def r_eval(args, model, val_loader, criterion, rank, local_rank, test_transform, world_size):
     # Begin eval
    test_accs = {}
    
    my_table = wandb.Table(columns=["Dataset", "accuracy"])

    clean_acc = validate(val_loader, model, criterion, args.start_step, rank, args)

    if local_rank ==0:
        my_table.add_data("ImageNet-200", clean_acc)
        test_accs['ImageNet-200'] = clean_acc

    r_dataset_class = get_r_dataset('in200')

    print(r_dataset_class)

    r_s_dst = r_dataset_class(
        root=args.data, train=False, transform=test_transform
    )

    r_sampler = torch.utils.data.distributed.DistributedSampler(r_s_dst, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

    r_s_loader = torch.utils.data.DataLoader(
                            r_s_dst, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True, sampler=r_sampler)
    
    r_acc = validate(r_s_loader, model, criterion, args.start_step, rank, args, corrupt=True)

    
    if local_rank == 0:
        my_table.add_data("ImageNet-200R", r_acc)
        test_accs["ImageNet-200R"] = r_acc

        wandb.log({f'Results table_{args.run_seed}': my_table})

    return


def r_eval_v2(loader, model, rank, use_amp=False):
    """
    Evaluate metrics in DDP context.

    Args:
        loader (DataLoader): Validation DataLoader.
        model (torch.nn.Module): Model to evaluate.
        rank (int): Current process rank.
        carton_class_index (int): Index of the "carton" class.
        use_amp (bool): Use automatic mixed precision (default: False).

    Returns:
        acc (float): Overall accuracy.
        p_carton (float): Average probability of "carton" class.
        carton_acc (float): Accuracy for "carton" class.
        p_carton_cond_carton (float): Conditional probability of "carton" class when it is the ground truth.
    """
    model.eval()

    total_pred = []
    total_label = []
    
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(rank, non_blocking=True)
            targets = targets.to(rank, non_blocking=True)

            outputs = model(images)

            # Compute probabilities using softmax
            probs = torch.softmax(outputs, dim=1)
            
            # Top-1 and Top-5 predictions
            preds_top1 = outputs.argmax(dim=1)  # Top-1 prediction
            _, preds_top5 = probs.topk(5, dim=1, largest=True, sorted=True)  # Top-5 predictions

            total_pred.append(preds_top1)
            total_label.append(targets)

            # Check if the correct label is in the top-5 predictions
            top5_correct = preds_top5.eq(targets.view(-1, 1).expand_as(preds_top5))  # Check if correct label is in top-5
            top5_acc = top5_correct.any(dim=1).float().mean()  # Average across the batch for Top-5 accuracy

    # Concatenate across all batches
    total_pred = torch.cat(total_pred).to(rank)
    total_label = torch.cat(total_label).to(rank)

    # Compute Top-1 accuracy
    acc_top1 = (total_pred == total_label).float().mean().to(rank)

    # Compute Top-5 accuracy (from the Top-5 accuracy computed during each batch)
    top5_acc = top5_acc.to(rank)

    # Reduce across all GPUs for both metrics
    for metric in [acc_top1, top5_acc]:
        dist.all_reduce(metric, op=dist.ReduceOp.SUM)
        metric /= dist.get_world_size()  # Average across all processes

    return acc_top1.item(), top5_acc.item()



def save_checkpoint(state, is_best, path, filename='checkpoint.pth.tar'):
    filename = os.path.join(path, filename)
    # torch.save(state, filename)

    wandb.save(filename)

    # if is_best:
    #     shutil.copyfile(filename, os.path.join(path, 'model_best.pth.tar'))
    if is_best:
        best_filepath = os.path.join(path, 'model_best.pth.tar')
        # torch.save(state, best_filepath)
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

        # print(f'pred: {pred}')
        # print(f'{target.view(1, -1).expand_as(pred)}')

        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(1.0 / batch_size))
        return res


if __name__ == '__main__':
    main()