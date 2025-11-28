# Modified from https://github.com/pytorch/examples/blob/main/imagenet/main.py

# =========================
# Standard library imports
# =========================
import argparse          
import os                
import time              
import warnings          
import random            
from socket import gethostname 

# =========================
# PyTorch core imports
# =========================
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Subset
from torchvision.transforms import v2 

# =========================
# Optional / logging
# =========================
import wandb  

# =========================
# Local project imports
# =========================
from models.simple_vit import SimpleVisionTransformer
from datasets.transforms import TFInceptionCrop, RandAugment17, get_transforms
from datasets import get_dataset
from utils import (
    AverageMeter, ProgressMeter, Summary,
    calculate_accuracy, save_checkpoint, 
    gather_tensor, broadcast_object, setup, 
    cleanup, is_primary, weight_decay_param, 
    get_mixup_collate
)
from engine import train

# =========================
# Optional / conditional imports
# =========================
try:
    import horovod.torch as hvd  # Only if using horovod
except ImportError:
    hvd = None

torch.set_float32_matmul_precision('high')

def get_args_parser():
    parser = argparse.ArgumentParser('PyTorch ImageNet Training', add_help=True)

    # -------------------
    # Dataset parameters
    # -------------------
    parser.add_argument('data', metavar='DIR', nargs='?', default='imagenet',
                        help='path to dataset (default: imagenet)')
    parser.add_argument('--dataset_name', type=str, default='in', help='dataset identifier')
    parser.add_argument('--workers', '-j', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('--torchvision-inception-crop', action='store_true',
                        help="Use torchvision's RandomResizedCrop")
    parser.add_argument('--fake-data', action='store_true', help="Use fake data to benchmark")

    # -------------------
    # Model parameters
    # -------------------
    parser.add_argument('--model', type=str, default='', help='model name / architecture')
    parser.add_argument('--deit', action='store_true', help='use DeiT model')
    parser.add_argument('--hidden-dim', default=384, type=int, metavar='N',
                        help='embedding dimension of the ViT')
    parser.add_argument('--input-resolution', default=224, type=int, metavar='RES',
                        help='input resolution (train/val crop size)')
    parser.add_argument('--patch-size', default=16, type=int, metavar='PS')
    parser.add_argument('--num-layers', default=12, type=int, metavar='N')
    parser.add_argument('--num-heads', default=6, type=int, metavar='N')
    parser.add_argument('--posemb', default='sincos2d', type=str,
                        choices=['none', 'sincos2d', 'learn'])
    parser.add_argument('--mlp-head', action='store_true', help='use MLP classification head')
    parser.add_argument('--representation-size', default=None, type=int, metavar='N',
                        help="size of MLP classification head hidden layer")
    parser.add_argument('--pool-type', default='gap', type=str, choices=['gap', 'tok'])
    parser.add_argument('--register', default=0, type=int, metavar='N',
                        help='number of additional token registers')
    parser.add_argument('--inhibition', action='store_true', help='enable inhibition')
    parser.add_argument('--inhibition_vector', action='store_true')
    parser.add_argument('--out_proj_bias', action='store_true')

    # -------------------
    # Training parameters
    # -------------------
    parser.add_argument('--epochs', default=90, type=int, metavar='N')
    parser.add_argument('--start-step', default=0, type=int, metavar='N')
    parser.add_argument('--batch-size', '-b', default=256, type=int, metavar='N',
                        help='total batch size per node / across GPUs')
    parser.add_argument('--accum-freq', default=1, type=int, help="gradient accumulation steps")
    parser.add_argument('--warmup', default=10000, type=int, help="number of warmup steps")
    parser.add_argument('--lr', '--learning-rate', default=1e-3, type=float, dest='lr',
                        help='maximum learning rate')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float, dest='weight_decay')
    parser.add_argument('--decoupled-weight-decay', default=True, action=argparse.BooleanOptionalAction,
                        help='apply decoupled weight decay')

    # -------------------
    # Checkpoint / evaluation
    # -------------------
    parser.add_argument('--resume', default='', type=str, metavar='PATH')
    parser.add_argument('--resume_paths', nargs='+', type=str)
    parser.add_argument('--evaluate', '-e', action='store_true')
    parser.add_argument('--log-steps', default=2500, type=int, metavar='N')
    parser.add_argument('--print-freq', '-p', default=100, type=int, metavar='N')

    # -------------------
    # Distributed training
    # -------------------
    parser.add_argument('--world-size', default=-1, type=int)
    parser.add_argument('--rank', default=-1, type=int)
    parser.add_argument('--gpu', default=None, type=int)
    parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str)
    parser.add_argument('--dist-backend', default='nccl', type=str)
    parser.add_argument('--multiprocessing-distributed', action='store_true')

    # -------------------
    # Logging / WandB
    # -------------------
    parser.add_argument('--name', default=None, type=str, help='experiment identifier')
    parser.add_argument('--logs', default=None, type=str, help='log folder path')
    parser.add_argument('--report-to', default='', type=str, help="options: ['wandb']")
    parser.add_argument('--wandb-notes', default='', type=str)
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)

    return parser


def main():
    # Parse args
    args = get_args_parser()

    # Naming for wandb
    date_str = args.name
    args.name = '-'.join([
        date_str,
        f"lr_{args.lr}",
        f"b_{args.batch_size}",
    ])
    args.wandb = 'wandb' in args.report_to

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

    # Setup Wandb logger
    if args.wandb and local_rank==0:
        wandb.login(key=os.environ["WANDB_KEY"])
        wandb.init(
            project=os.environ["WANDB_PROJECT"],
            name=args.name,
            id=wandb.util.generate_id(),
            tags=args.wandb_tags,
            resume='auto',
            config=vars(args),
        )

    # Create model and wrap with DDP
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
        inhibition_vector = args.inhibition_vector
    ).to(local_rank)

    ddp_model = DDP(model,device_ids=[local_rank])

    # Only apply weight decay to weights and inhibition strength (not bias and layer norm)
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

    # Define transforms
    randaug, inception_crop, value_range = get_transforms(args)
    collate = get_mixup_collate(num_classes=1000, alpha=0.2)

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

    # Load datasets
    dataset_class = get_dataset(args.dataset_name)
    train_dataset = dataset_class(root=args.data, train=True,
                                    transform=train_transform)
    val_dataset = dataset_class(root=args.data, train=False, transform=test_transform)

    # Sampler for distributed training
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

    # Create training loaders. Mixup integrated in the collate function
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler,
        collate_fn=collate, drop_last=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, sampler=val_sampler)
    
    # Scheduler settings
    n = len(train_dataset)
    total_steps = round(n * args.epochs / args.batch_size) # needed for scheduler

    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: step / args.warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - args.warmup)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [args.warmup])

    best_acc1 = 0.0

    # Optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            elif torch.cuda.is_available():
                # Map model to be loaded to the correct GPU
                checkpoint = torch.load(args.resume, map_location=f'cuda:{local_rank}')

            args.start_step = checkpoint['step']
            best_acc1 = checkpoint['best_acc1']  # no .to() needed
            ddp_model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            print("=> loaded checkpoint '{}' (step {})"
                  .format(args.resume, checkpoint['step']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    # Start training loop
    best_acc1 = train(train_loader, val_loader, args.start_step, total_steps, ddp_model, criterion, optimizer, scheduler, local_rank, args, best_acc1)

    # Wait for all ranks to finish before closing wandb
    dist.barrier()
        
    if local_rank == 0:
        wandb.finish()


if __name__ == '__main__':
    main()