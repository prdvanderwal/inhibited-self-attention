# License: Apache-2.0

# =======================
# Standard library imports
# =======================
import argparse
import datetime
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

# =======================
# Third-party imports
# =======================
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
import wandb

# =======================
# Local project imports
# =======================
import util.misc as utils
from util.get_param_dicts import get_param_dict
from util.logger import setup_logger
from util.slconfig import DictAction, SLConfig
from util.utils import ModelEma, BestMetricHolder

import datasets
from datasets import build_dataset, get_coco_api_from_dataset
from engine import evaluate, train_one_epoch, final_test

def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)

    # -------------------
    # Config and options
    # -------------------
    parser.add_argument('--config_file', '-c', type=str, required=True)
    parser.add_argument('--options', nargs='+', action=DictAction,
                        help='override config options with key=value pairs')

    # -------------------
    # Dataset parameters
    # -------------------
    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--coco_path', type=str, default='/tmp/dataset/coco/')
    parser.add_argument('--data_path', type=str, help='path to dataset root, e.g., VOCdevkit for VOC')
    parser.add_argument('--coco_panoptic_path', type=str)
    parser.add_argument('--remove_difficult', action='store_true')
    parser.add_argument('--fix_size', action='store_true')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--inhibition', action='store_true', help='Enable inhibition mechanism in attention')

    # -------------------
    # Training / evaluation
    # -------------------
    parser.add_argument('--output_dir', default='', help='directory to save outputs')
    parser.add_argument('--note', default='', help='notes for the experiment')
    parser.add_argument('--device', default='cuda', help='device for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--pretrain_model_path', help='load from another checkpoint')
    parser.add_argument('--finetune_ignore', type=str, nargs='+')
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--find_unused_params', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    parser.add_argument('--save_log', action='store_true')
    parser.add_argument('--pool_type', type=str, default='gap', choices=['gap', 'tok'])

    # -------------------
    # Distributed training
    # -------------------
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='env://')
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--local_rank', type=int)
    parser.add_argument('--amp', action='store_true', help='mixed precision training')

    # -------------------
    # Misc / logging
    # -------------------
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)
    parser.add_argument('--accum_iter', type=int, default=8)
    parser.add_argument('--warmup_epochs', type=float, default=3)
    parser.add_argument('--strong_aug', action='store_true')

    # -------------------
    # COCO-B
    # -------------------
    parser.add_argument('--coco_b_path', type=str, default='/tmp/dataset/coco-b')
    parser.add_argument('--coco_ood_path', type=str, default='/tmp/dataset/coco-ood')
    parser.add_argument('--inhibited_dino', action='store_true', help='Use Inhibited DINO with negative attention')
    
    return parser


def build_model_main(args):
    # we use register to maintain models from catdet6 on.
    from models.registry import MODULE_BUILD_FUNCS
    from models.dino.dino_simple_vit import build_dino_simple_vit
    assert args.modelname in MODULE_BUILD_FUNCS._module_dict
    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    model, criterion, postprocessors = build_func(args)
    return model, criterion, postprocessors


def save_checkpoint(state, is_best, path, filename='checkpoint.pth.tar'):
    filename = os.path.join(path, filename)
    torch.save(state, filename)

    wandb.save(filename)

    if is_best:
        best_filepath = os.path.join(path, 'model_best.pth.tar')
        torch.save(state, best_filepath)
        wandb.save(best_filepath)


def main(args):

    # --------------------------
    # Distributed setup & device
    # --------------------------
    utils.init_distributed_mode(args)
    device = torch.device(args.device)

    # --------------------------
    # Seed & reproducibility
    # --------------------------
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # --------------------------
    # Setup Logging
    # --------------------------
    if args.rank==0:
        wandb.login(key="27656ca0b0297d3f09e317d7a47bd97275cc33a1")
        wandb.init(
            project="Negative-Attention",
            name=args.name,
            id=wandb.util.generate_id(),
            tags=args.wandb_tags,
            resume='auto',
            config=vars(args),
        )

        wandb.define_metric("train/*", step_metric="global_step")
        wandb.define_metric("test/*", step_metric="epoch")
    
        os.makedirs(args.output_dir, exist_ok=True)

    logger = setup_logger(output=os.path.join(args.output_dir, 'info.txt'), distributed_rank=args.rank, color=False, name="detr")
    logger.info("git:\\n  {}\n".format(utils.get_sha()))
    logger.info("Command: "+' '.join(sys.argv))
    if args.rank == 0:
        save_json_path = os.path.join(args.output_dir, "config_args_all.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
        logger.info(f"Full config saved to {save_json_path}")
    logger.info('world size: {}'.format(args.world_size))
    logger.info('rank: {}'.format(args.rank))
    logger.info('local_rank: {}'.format(args.local_rank))

    # --------------------------
    # Load config & merge args
    # --------------------------
    print(f"Loading config file from {args.config_file}")
    time.sleep(args.rank * 0.02)
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    if args.rank == 0:
        save_cfg_path = os.path.join(args.output_dir, "config_cfg.py")
        cfg.dump(save_cfg_path)
        save_json_path = os.path.join(args.output_dir, "config_args_raw.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)


    for k,v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
        else:
            raise ValueError("Key {} can used by args only".format(k))

    if not getattr(args, 'use_ema', None):
        args.use_ema = False
    if not getattr(args, 'debug', None):
        args.debug = False 

    # --------------------------
    # Build model, EMA
    # --------------------------
    model, criterion, postprocessors = build_model_main(args)
    wo_class_error = False
    model.to(device)

    # ema
    if args.use_ema:
        ema_m = ModelEma(model, args.ema_decay)
    else:
        ema_m = None

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=args.find_unused_params)
        model_without_ddp = model.module

    param_dicts = get_param_dict(args, model_without_ddp)
    
    # --------------------------
    # Prepare datasets & loaders
    # --------------------------
    dataset_train = build_dataset(image_set='train', args=args)
    dataset_val = build_dataset(image_set='val', args=args)
    
    if args.eval:
        dataset_b = build_dataset(image_set='coco-b-full', args=args)
        sampler_b = DistributedSampler(dataset_b, shuffle=False)
        data_loader_b = DataLoader(dataset_b, 1, sampler=sampler_b,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers)

    if args.distributed:
        sampler_train = DistributedSampler(dataset_train)
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn, num_workers=args.num_workers)
    data_loader_val = DataLoader(dataset_val, 1, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers)
    
    if args.dataset_file == "coco_panoptic":
        coco_val = datasets.coco.build("val", args)
        base_ds = get_coco_api_from_dataset(coco_val)
    else:
        base_ds = get_coco_api_from_dataset(dataset_val)
        if args.eval:
            base_ds_b = get_coco_api_from_dataset(dataset_b)
    
    # --------------------------
    # Optimizer & LR scheduler
    # --------------------------
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    
    num_gpus = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    effective_batch_size = args.batch_size * num_gpus * args.accum_iter  # if you're using `accum_iter`
    total_steps = round(len(dataset_train) * args.epochs / effective_batch_size)
    total_logging_steps = round(len(dataset_train) * args.epochs)
    args.warmup = round(args.warmup_epochs * len(dataset_train) / effective_batch_size)
    
    # Learning rate schedulers
    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: step / args.warmup if step < args.warmup else 1.0)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - args.warmup)
    lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[args.warmup])

    print(f"""
    Training Schedule Summary:
    --------------------------
    Number of GPUs:        {num_gpus}
    Batch size per GPU:    {args.batch_size}
    Effective batch size:   {effective_batch_size}
    Effective optimizer steps:  {total_steps}
    Total logging steps:    {total_logging_steps}
    Warmup epochs:         {args.warmup_epochs}
    Warmup steps:          {args.warmup * effective_batch_size}
    Learning rate schedule:
    - Warmup: linear increase from 0 to base LR over {args.warmup} steps
    - Cosine Annealing: from base LR to 0 over {total_steps - args.warmup} steps
    """)
    
    # --------------------------
    # Resume checkpoint
    # --------------------------
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        if args.use_ema:
            if 'ema_model' in checkpoint:
                ema_m.module.load_state_dict(utils.clean_state_dict(checkpoint['ema_model']))
            else:
                del ema_m
                ema_m = ModelEma(model, args.ema_decay)                

        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1


    # --------------------------
    # Eval only
    # --------------------------
    if args.eval:

        os.environ['EVAL_FLAG'] = 'TRUE'
        
        # Eval on validation set
        final_test(model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir, wo_class_error=wo_class_error, args=args, table_name='coco-val2017')    

        # Eval on coco-b
        final_test(model, criterion, postprocessors, data_loader_b, base_ds_b, device, args.output_dir, wo_class_error=wo_class_error, args=args, table_name='coco-b')
        return


    print("Start training")
    start_time = time.time()
    best_map_holder = BestMetricHolder(use_ema=args.use_ema)

    for epoch in range(args.start_epoch, args.epochs):
        epoch_start_time = time.time()

        # Distributed epoch setup
        if args.distributed:
            sampler_train.set_epoch(epoch)

        # ------------------------
        # Train
        # ------------------------
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, wo_class_error=wo_class_error,
            lr_scheduler=lr_scheduler, args=args,
            logger=(logger if args.save_log else None),
            ema_m=ema_m,
        )

        # ------------------------
        # Validation
        # ------------------------
        test_stats, evaluator = evaluate(
            model, criterion, postprocessors,
            data_loader_val, base_ds, device, args.output_dir,
            wo_class_error=wo_class_error, args=args,
            logger=(logger if args.save_log else None),
        )

        # Track best checkpoint
        map_regular = test_stats["coco_eval_bbox"][0]
        is_best = best_map_holder.update(map_regular, epoch, is_ema=False)

        # ------------------------
        # Save checkpoint & logs
        # ------------------------
        if utils.is_main_process():
            weights = {
                "model": model_without_ddp.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "args": args,
            }
            save_checkpoint(weights, is_best, wandb.run.dir)

        log_stats = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"test_{k}": v for k, v in test_stats.items()},
            "epoch": epoch,
            "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "epoch_time": str(datetime.timedelta(seconds=int(time.time() - epoch_start_time))),
        }

        if args.output_dir and utils.is_main_process():
            with (args.output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    print(f"Training time: {str(datetime.timedelta(seconds=int(total_time)))}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)





