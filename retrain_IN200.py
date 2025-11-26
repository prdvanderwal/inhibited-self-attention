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
from collections import OrderedDict

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

import torchvision.datasets as datasets
import torchvision.models as models
from torchvision.transforms import v2
from torch.utils.data import Subset

from simple_vit import SimpleVisionTransformer
from transforms import TFInceptionCrop, RandAugment17

import wandb

from project.dsets import get_dataset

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
parser.add_argument('--epochs', default=10, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--log-steps', default=2500, type=int, metavar='N',
                    help='eval and log every N steps')
parser.add_argument('--start-step', default=0, type=int, metavar='N',
                    help='manual step number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument("--accum-freq", default=1, type=int,
                    help="Update the model every --acum-freq steps.")
parser.add_argument("--warmup", default=1000, type=int,
                    help="Number of steps to warmup for.")
parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float,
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
parser.add_argument('--dataset_name', type=str, default='in')
parser.add_argument('--inhibition_vector', action='store_true')
parser.add_argument('--deit', action='store_true')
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


mixup = v2.MixUp(alpha=0.2, num_classes=200)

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
    return (p.ndim >= 2 and n.endswith('weight')) or n.endswith('inhibition_strength')

def main():
    args = parser.parse_args()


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

    date_str = args.name
    args.name = '-'.join([
        date_str,
        f"lr_{args.lr}",
        f"b_{args.batch_size}",
    ])

    log_base_path = os.path.join(args.logs, args.name)
    args.checkpoint_path = os.path.join(log_base_path, "checkpoints")
    args.wandb = 'wandb' in args.report_to

    global best_acc1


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


    # create model
    if args.deit:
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
            inhibition_vector = args.inhibition_vector
        ).to(local_rank)

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            elif torch.cuda.is_available():
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            if args.deit:
                model.load_state_dict(checkpoint['model'])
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
                model.load_state_dict(new_state_dict)
                print("=> loaded checkpoint '{}' (step {})"
                    .format(args.resume, checkpoint['step']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    if args.deit:
        num_ftrs = model.head.in_features  # Adjust based on your model structure
        model.head = nn.Linear(num_ftrs, 200).to(local_rank)
        model.head_dist = nn.Linear(num_ftrs, 200).to(local_rank)
        # Initialize weights and biases
        nn.init.trunc_normal_(model.head.weight, std=2e-5)
        nn.init.zeros_(model.head.bias)
        nn.init.trunc_normal_(model.head_dist.weight, std=2e-5)
        nn.init.zeros_(model.head_dist.bias)
        model.num_classes = 200

        # Freeze all layers except the new classification head
        for param in model.parameters():
            param.requires_grad = False
        for param in model.head.parameters():
            param.requires_grad = True
        for param in model.head_dist.parameters():
            param.requires_grad = True
    else:
        num_ftrs = model.heads.head.in_features  # Adjust based on your model structure
        model.heads.head = nn.Linear(num_ftrs, 200).to(local_rank)
        # Initialize weights and biases
        nn.init.trunc_normal_(model.heads.head.weight, std=2e-5)
        nn.init.zeros_(model.heads.head.bias)
        model.num_classes = 200

        # Freeze all layers except the new classification head
        for param in model.parameters():
            param.requires_grad = False
        for param in model.heads.head.parameters():
            param.requires_grad = True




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


    config = ml_collections.ConfigDict()
    config.seed = 32
    dataset_class = get_dataset('in200')
    train_dataset = dataset_class(root=args.data, train=True,
                                    transform=train_transform)
    
    img_sz = dataset_class.image_size
    num_classes = dataset_class.num_classes
    print(f'num classes {num_classes}')

    val_dataset = dataset_class(root=args.data, train=False, transform=test_transform)

    n = len(train_dataset)
    print(f'We have {n} training samples')
    total_steps = round(n * args.epochs / args.batch_size)

    # if args.distributed:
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
        params_file = os.path.join(args.logs, args.name, "params.txt")
        wandb.save(params_file)

    train(train_loader, val_loader, args.start_step, total_steps, ddp_model, criterion, optimizer, scheduler, local_rank, args)


def train(train_loader, val_loader, start_step, total_steps, model, criterion, optimizer, scheduler, rank, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        total_steps,
        [batch_time, data_time, losses, top1, top5])

    # switch to train mode
    model.train()
    end = time.time()
    best_acc1 = 0

    def infinite_loader():
        while True:
            yield from train_loader

    for step, (images, target) in zip(range(start_step + 1, total_steps + 1), infinite_loader()):
        # measure data loading time
        data_time.update(time.time() - end)

        # move data to the same device as model
        images = images.to(rank, non_blocking=True)
        target = target.to(rank, non_blocking=True)
        step_loss = step_acc1 = step_acc5 = 0.0

        for img, trt in zip(images.chunk(args.accum_freq), target.chunk(args.accum_freq)):
            # compute output
            output = model(img)

            loss = criterion(output, trt)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, trt, topk=(1, 5), class_prob=True)
            step_loss += loss.item()
            step_acc1 += acc1[0].item()
            step_acc5 += acc5[0].item()

            # compute gradient
            (loss / args.accum_freq).backward()

        step_loss /= args.accum_freq
        step_acc1 /= args.accum_freq
        step_acc5 /= args.accum_freq

        losses.update(step_loss, images.size(0))
        top1.update(step_acc1, images.size(0))
        top5.update(step_acc5, images.size(0))

        # do SGD step
        l2_grads = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if step % args.print_freq == 0:
            progress.display(step)
            if args.wandb and rank==0:

                with torch.no_grad():
                    l2_params = sum(p.square().sum().item() for _, p in model.named_parameters())

                samples_per_second_per_gpu = args.batch_size / batch_time.val
                samples_per_second = samples_per_second_per_gpu * args.world_size
                log_data = {
                        "train/loss": step_loss,
                        "train/acc@1": step_acc1,
                        "train/acc@5": step_acc5,
                        "data_time": data_time.val,
                        "batch_time": batch_time.val,
                        "samples_per_second": samples_per_second,
                        "samples_per_second_per_gpu": samples_per_second_per_gpu,
                        "lr": scheduler.get_last_lr()[0],
                        "l2_grads": l2_grads.item(),
                        "l2_params": math.sqrt(l2_params)
                    }
                wandb.log(log_data, step=step)

        # # Corrected the logging of inhibition strength gradients
        # **{f"inhb/inhb_strength_grad_layer_{i + 1}": layer.self_attention.inhibition_strength_grad.item() 
        # if layer.self_attention.inhibition_strength_grad is not None 
        # else 0 for i, layer in enumerate(model.module.encoder.layers)},
        # # Corrected the logging of inhibition strengths
        # **{f"inhb/inhb_strength_layer_{i + 1}": layer.self_attention.inhibition_strength.item() 
        # if layer.self_attention.inhibition_strength is not None 
        # else 0 for i, layer in enumerate(model.module.encoder.layers)}
        
        if (step % args.log_steps == 0 or step == total_steps):
            
            # dist.barrier() # synchronize before eval
            
            # if rank==0:

            acc1 = validate(val_loader, model, criterion, step, rank, args)

            # remember best acc@1 and save checkpoint
            is_best = acc1 > best_acc1
            best_acc1 = max(acc1, best_acc1)

            if rank==0:
                checkpoint_dir = wandb.run.dir
                save_checkpoint({
                    'step': step,
                    'state_dict': model.state_dict(),
                    'best_acc1': best_acc1,
                    'optimizer' : optimizer.state_dict(),
                    'scheduler' : scheduler.state_dict()
                }, is_best, checkpoint_dir)

        scheduler.step()


def validate(val_loader, model, criterion, step, rank, args):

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

    # switch to evaluate mode
    model.eval()

    run_validate(val_loader)
    top1.all_reduce()
    top5.all_reduce()

    if (len(val_loader.sampler) * args.world_size < len(val_loader.dataset)):
        aux_val_dataset = Subset(val_loader.dataset,
                                 range(len(val_loader.sampler) * args.world_size, len(val_loader.dataset)))
        aux_val_loader = torch.utils.data.DataLoader(
            aux_val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True)
        run_validate(aux_val_loader, len(val_loader))

    progress.display_summary()

    if args.wandb and rank==0:
        log_data = {
            'val/loss': losses.avg,
            'val/acc@1': top1.avg,
            'val/acc@5': top5.avg,
        }
        wandb.log(log_data, step=step)

    return top1.avg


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