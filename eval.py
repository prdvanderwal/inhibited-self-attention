# Modified from https://github.com/pytorch/examples/blob/main/imagenet/main.py

# ------------------------
# Standard library imports
# ------------------------
import argparse
import os
import random
import warnings
from datetime import datetime
from collections import OrderedDict
from socket import gethostname
import json

# ------------------------
# Third-party imports
# ------------------------
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.backends.cudnn as cudnn
import torch.nn.functional as F  # only keep if used
import torch.utils.data
import torch.utils.data.distributed
from torch.nn.parallel import DistributedDataParallel as DDP

import torchvision.datasets as datasets
from torchvision.transforms import v2
from torch.utils.data import Subset

from timm.models import create_model
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassAccuracy
from tqdm import tqdm
import ml_collections
import wandb

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

# ------------------------
# Local imports
# ------------------------
from models.simple_vit import SimpleVisionTransformer
from models import deit
from datasets.transforms import TFInceptionCrop, RandAugment17, get_transforms
from datasets import get_dataset, get_c_dataset, get_r_dataset, get_c_bar_dataset
from utils import (
    AverageMeter, ProgressMeter, Summary,
    calculate_accuracy, save_checkpoint, 
    gather_tensor, broadcast_object, setup, 
    cleanup, is_primary, weight_decay_param, 
    get_mixup_collate
)
from engine import validate
from imagenet_w import AddWatermark


# "(...)/python3.10/site-packages/torch/_inductor/compile_fx.py:140: UserWarning: TensorFloat32 tensor cores for float32 matrix multiplication available but not enabled. Consider setting `torch.set_float32_matmul_precision('high')` for better performance."
torch.set_float32_matmul_precision('high')

def get_args_parser():
    parser = argparse.ArgumentParser('PyTorch ImageNet Training', add_help=True)

    # -------------------
    # Dataset parameters
    # -------------------
    parser.add_argument('data', metavar='DIR', nargs='?', default='imagenet',
                        help='path to dataset (default: imagenet)')
    parser.add_argument('--dataset_name', type=str, default='in', help='dataset identifier')
    parser.add_argument('--r_dataset', action='store_true', help='use R dataset variant')
    parser.add_argument('--imagenet_w', action='store_true', help='use ImageNet-W variant')
    parser.add_argument('--num_classes', type=int, default=1000)
    parser.add_argument('--workers', '-j', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('--fake-data', action='store_true', help="use fake data to benchmark")

    # -------------------
    # Model parameters
    # -------------------
    parser.add_argument('--model', type=str, default='', help='model name / architecture')
    parser.add_argument('--deit', action='store_true', help='use DeiT model')
    parser.add_argument('--hidden-dim', default=384, type=int, metavar='N',
                        help='embedding dimension of the ViT (default: 384)')
    parser.add_argument('--input-resolution', default=224, type=int, metavar='RES',
                        help='input resolution, train/val crop size (default: 224)')
    parser.add_argument('--patch-size', default=16, type=int, metavar='PS')
    parser.add_argument('--num-layers', default=12, type=int, metavar='N')
    parser.add_argument('--num-heads', default=6, type=int, metavar='N')
    parser.add_argument('--posemb', default='sincos2d', type=str, choices=['none', 'sincos2d', 'learn'])
    parser.add_argument('--mlp-head', action='store_true',
                        help='Use a MLP classification head instead of a single linear layer')
    parser.add_argument('--representation-size', default=None, type=int, metavar='N',
                        help='hidden layer size of MLP classification head (defaults to --hidden-dim)')
    parser.add_argument('--pool-type', default='gap', type=str, choices=['gap', 'tok'])
    parser.add_argument('--register', default=0, type=int,
                        help='Number of additional token registers (see https://arxiv.org/abs/2309.16588)')
    parser.add_argument('--inhibition', action='store_true', help='enable inhibition mechanism')
    parser.add_argument('--inhibition_vector', action='store_true')
    parser.add_argument('--out_proj_bias', action='store_true')
    parser.add_argument('--c_bar', action='store_true', help='enable class-bar variant')

    # -------------------
    # Training parameters
    # -------------------
    parser.add_argument('--epochs', default=90, type=int, metavar='N')
    parser.add_argument('--start-step', default=0, type=int, metavar='N')
    parser.add_argument('--batch-size', '-b', default=128, type=int,
                        help='total batch size per node / across GPUs')
    parser.add_argument('--accum-freq', default=1, type=int, help='update model every --accum-freq steps')
    parser.add_argument('--warmup', default=10000, type=int, help='number of warmup steps')
    parser.add_argument('--lr', '--learning-rate', default=1e-3, type=float, dest='lr', help='maximum learning rate')
    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float, dest='weight_decay', help='weight decay')
    parser.add_argument('--decoupled-weight-decay', default=True, action=argparse.BooleanOptionalAction,
                        help='apply decoupled weight decay (w/o multiplying by LR)')
    parser.add_argument('--torchvision-inception-crop', action='store_true',
                        help="Switch to torchvision's RandomResizedCrop()")

    # -------------------
    # Checkpoint / evaluation
    # -------------------
    parser.add_argument('--resume', default='', type=str, help='path to latest checkpoint')
    parser.add_argument('--resume_paths', nargs='+', type=str, help='multiple checkpoints to resume from')
    parser.add_argument('--evaluate', '-e', action='store_true', help='evaluate model on validation set')
    parser.add_argument('--log-steps', default=2500, type=int, metavar='N')
    parser.add_argument('--print-freq', '-p', default=100, type=int, metavar='N')
    parser.add_argument('--multiple_seeds', nargs='+', type=int, help='run experiments with multiple seeds')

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
    parser.add_argument('--logs', default='./logs/', type=str, help='where to store logs')
    parser.add_argument('--name', default=None, type=str, help='experiment identifier')
    parser.add_argument('--report-to', default='', type=str, help="logging service, e.g., 'wandb'")
    parser.add_argument('--wandb-notes', default='', type=str)
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)

    return parser



def main():
    args = get_args_parser()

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
                num_classes=args.num_classes,
                inhibition_vector = args.inhibition_vector
            ).to(local_rank)


        # optionally resume from a checkpoint
        if args.resume_paths[path_idx]:
            if os.path.isfile(args.resume_paths[path_idx]):
                print("=> loading checkpoint '{}'".format(args.resume_paths[path_idx]))
                if args.gpu is None:
                    checkpoint = torch.load(args.resume_paths[path_idx])
                elif torch.cuda.is_available():
                    # Map model to be loaded to the correct GPU
                    checkpoint = torch.load(args.resume, map_location=f'cuda:{local_rank}')
                if args.deit:
                    model.load_state_dict(checkpoint['model'])
                    print("=> loaded checkpoint '{}' (epoch {})"
                        .format(args.resume_paths[path_idx], checkpoint['epoch']))
                else:
                    # args.start_step = checkpoint['step']
                    best_acc1 = checkpoint['best_acc1']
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


        if args.decoupled_weight_decay:
            args.weight_decay /= args.lr
        criterion = nn.CrossEntropyLoss().to(local_rank)
    
        # Define transforms
        _, _, value_range = get_transforms(args)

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

        dataset_class = get_dataset(args.dataset_name)
        val_dataset = dataset_class(root=args.data, train=False, transform=test_transform)
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True, sampler=val_sampler)


        # Evaluate on the clean validation set
        clean_acc = validate(val_loader, ddp_model, criterion, args.start_step, rank, args)


        if not args.r_dataset and not args.imagenet_w and not args.imagenet_d:
            print('Processing ImageNet-C')
            c_eval(args,ddp_model, val_loader, criterion, rank, local_rank, test_transform, world_size, is_c_bar=args.c_bar)
       
        elif args.imagenet_w:
            print('Processing ImageNet-W')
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
            r_eval(args,ddp_model, val_loader, criterion, rank, local_rank, test_transform, world_size)
    
        # Synchronize all ranks before finishing wandb
        dist.barrier()
        
    if local_rank == 0:
        wandb.finish()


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



def c_eval(args, model, val_loader, criterion, rank, local_rank, test_transform, world_size, is_c_bar=False):
    """
    Evaluate the model on ImageNet-C or C-Bar under DDP.

    Computes:
        - Clean accuracy.
        - Accuracy for each corruption × severity.
        - Mean corruption accuracy.

    Logs results to W&B on the primary process.

    Args:
        args: Argument namespace.
        model: DDP-wrapped model.
        val_loader: Clean validation loader.
        criterion: Loss function.
        rank: Global DDP rank.
        local_rank: Local GPU ID.
        test_transform: Validation/test transform.
        world_size: Number of DDP processes.
        is_c_bar: Use C-Bar instead of ImageNet-C.

    Returns:
        None
    """
        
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
    """
    Evaluate the model on ImageNet-R under DDP.

    Computes:
        - Clean ImageNet-200 accuracy.
        - Robustness accuracy on ImageNet-R.

    Logs results to W&B on the primary process.

    Args:
        args: Argument namespace.
        model: DDP-wrapped model.
        val_loader: Clean validation loader.
        criterion: Loss function.
        rank: Global DDP rank.
        local_rank: Local GPU ID.
        test_transform: Validation/test transform.
        world_size: Number of DDP processes.

    Returns:
        None
    """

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

if __name__ == '__main__':
    main()