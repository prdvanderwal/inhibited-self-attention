import time
import math
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Subset

import wandb

from utils import AverageMeter, ProgressMeter, Summary, calculate_accuracy, save_checkpoint

def train(train_loader, val_loader, start_step, total_steps, model, criterion, optimizer, scheduler, rank, args, best_acc1):
    """
    Run the main training loop with gradient accumulation and periodic validation.

    Args:
        train_loader: Distributed training dataloader.
        val_loader: Distributed validation dataloader.
        start_step: Global step to resume from.
        total_steps: Total number of training steps.
        model: (DDP-wrapped) model used for forward + backward passes.
        criterion: Loss function.
        optimizer: Optimizer instance.
        scheduler: Learning-rate scheduler.
        rank: GPU index for this process.
        args: Training configuration (batch size, accumulation, logging, etc.).
        best_acc1: Best top-1 accuracy so far (used for checkpointing).

    Returns:
        Updated best top-1 accuracy after training completes.
    """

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
    best_acc1 = best_acc1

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
            acc1, acc5 = calculate_accuracy(output, trt, topk=(1, 5), class_prob=True)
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
                        "l2_params": math.sqrt(l2_params),
                    }
                wandb.log(log_data, step=step)



        if (step % args.log_steps == 0 or step == total_steps):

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
        
    return best_acc1


def validate(val_loader, model, criterion, step, rank, args):
    """
    Run distributed validation and compute averaged top-1/top-5 accuracy.

    Args:
        val_loader: Distributed validation dataloader.
        model: (DDP-wrapped) model in eval mode.
        criterion: Loss function used for reporting validation loss.
        step: Current global step for logging.
        rank: GPU index for this process.
        args: Configuration with batch size, print frequency, and world size.

    Returns:
        top-1 accuracy averaged across all devices.
    """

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
                    acc1, acc5 = calculate_accuracy(output, trt, topk=(1, 5))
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

