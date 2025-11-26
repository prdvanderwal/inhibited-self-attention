"""
Training and evaluation functions for DINO object detection.

This module contains the main training loop, evaluation functions,
and utilities for model training with Inhibited Self-Attention (ISA).
"""

# Standard library imports
import gc
import math
import os
import sys
import traceback
from itertools import islice
from pathlib import Path
from typing import Iterable

# Third-party imports
import torch
import torch.distributed as dist
import torchvision.transforms as T
import wandb

# Local imports
from datasets.coco_eval import CocoEvaluator
from datasets.panoptic_eval import PanopticEvaluator
from util import box_ops
import util.misc as utils
from util.utils import slprint, to_device


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0,
                    wo_class_error=False, lr_scheduler=None, args=None, logger=None, ema_m=None, val_transform=None):
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    accum_iter = getattr(args, 'accum_iter', 1)
    model.train()
    criterion.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = 100
    _cnt = 0

    optimizer.zero_grad()

    print(f'\nStarting epoch {epoch}\n')

    for step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header, logger=logger)):

        samples = samples.to(device)
        targets = [{k: v.to(device) if hasattr(v, "to") else v for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=args.amp):
            
            if args.use_dn:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)

            loss_dict = criterion(outputs, targets)
            weight_dict = criterion.weight_dict
            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k] for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()
    

        # normalize loss by accumulation steps
        loss = losses / accum_iter

        if args.amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()
    
        if (step + 1) % accum_iter == 0:
            
            if args.amp:
                if max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                optimizer.step()

            optimizer.zero_grad()
            lr_scheduler.step()
            
            
        metric_logger.update(loss=loss_value)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if args.debug and _cnt % 500 == 0:
            print("BREAK!"*5)
            break

        if _cnt % print_freq == 0:
            if utils.is_main_process():
                global_step = epoch * len(data_loader) + _cnt
                log_data = {'train/loss': loss_value,
                            'train/lr_head': optimizer.param_groups[0]["lr"],
                            'train/lr_fpn': optimizer.param_groups[1]["lr"],
                            'train/lr_backbone': optimizer.param_groups[2]["lr"]}
                wandb.log(log_data, step=global_step)

        _cnt += 1
            

    if getattr(criterion, 'loss_weight_decay', False):
        criterion.loss_weight_decay(epoch=epoch)
    if getattr(criterion, 'tuning_matching', False):
        criterion.tuning_matching(epoch)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    resstat = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    if getattr(criterion, 'loss_weight_decay', False):
        resstat.update({f'{k}_weight': v for k, v in criterion.weight_dict.items()})
    return resstat


@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False, args=None, logger=None, epoch=0):
    try:
        need_tgt_for_training = args.use_dn
    except:
        need_tgt_for_training = False

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # Initialize evaluators based on dataset type
    if args.dataset_file == 'coco':
        iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
        print(iou_types)
        useCats = True
        try:
            useCats = args.useCats
        except:
            useCats = True
        if not useCats:
            print("useCats: {} !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!".format(useCats))
        evaluator = CocoEvaluator(base_ds, iou_types, useCats=useCats)
    else:
        evaluator = None 

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )
    
    print_freq = 100

    _cnt = 0
    output_state_dict = {} # for debug only

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header, logger=logger):
        samples = samples.to(device)

        # targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        targets = [{k: v.to(device) if hasattr(v, "to") else v for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=args.amp):
            if need_tgt_for_training:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)

            loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_value = sum(loss_dict_reduced_scaled.values())
        metric_logger.update(loss=loss_value) #**loss_dict_reduced_scaled,**loss_dict_reduced_unscaled
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)

        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        
        if args.dataset_file == 'coco':
            res = {target['image_id'].item(): output for target, output in zip(targets, results)}

        if evaluator is not None:
            evaluator.update(res)

        if panoptic_evaluator is not None:
            res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
            for i, target in enumerate(targets):
                image_id = target["image_id"].item()
                file_name = f"{image_id:012d}.png"
                res_pano[i]["image_id"] = image_id
                res_pano[i]["file_name"] = file_name

            panoptic_evaluator.update(res_pano)

        _cnt += 1
        if args.debug:
            if _cnt % 300 == 0:
                print("BREAK!"*5)
                break


    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if evaluator is not None:
        evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # # accumulate predictions from all images
    if evaluator is not None and args.dataset_file == 'coco':
        evaluator.accumulate()
        evaluator.summarize()
        
    panoptic_res = None
    if panoptic_evaluator is not None:
        panoptic_res = panoptic_evaluator.summarize()
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    if evaluator is not None:
        if args.dataset_file == 'coco':
            if 'bbox' in postprocessors.keys():
                stats['coco_eval_bbox'] = evaluator.coco_eval['bbox'].stats.tolist()

                COCO_METRICS = [
                    "mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
                    "AR@1", "AR@10", "AR@100", "AR_small", "AR_medium", "AR_large"
                ]
                
                coco_stats = evaluator.coco_eval['bbox'].stats
                mAP = float(coco_stats[0])

                if utils.is_main_process():
                    log_data = {"epoch": epoch, "test/loss": float(loss_value)}
                    # Add all metrics as test/<name>
                    for name, value in zip(COCO_METRICS, coco_stats):
                        log_data[f"test/{name}"] = float(value)

                    wandb.log(log_data)
            if 'segm' in postprocessors.keys():
                stats['coco_eval_masks'] = evaluator.coco_eval['segm'].stats.tolist()
        
    if panoptic_res is not None:
        stats['PQ_all'] = panoptic_res["All"]
        stats['PQ_th'] = panoptic_res["Things"]
        stats['PQ_st'] = panoptic_res["Stuff"]



    return stats, evaluator


@torch.no_grad()
def final_test(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False, args=None, logger=None, epoch=0, table_name='results', ood_cat=''):
    try:
        need_tgt_for_training = args.use_dn
    except:
        need_tgt_for_training = False

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # Initialize evaluators based on dataset type
    if args.dataset_file == 'coco':
        iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
        print(iou_types)
        useCats = True
        try:
            useCats = args.useCats
        except:
            useCats = True
        if not useCats:
            print("useCats: {} !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!".format(useCats))
        evaluator = CocoEvaluator(base_ds, iou_types, useCats=useCats)

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )
    
    print_freq = 100

    _cnt = 0
    output_state_dict = {}

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header, logger=logger):
        samples = samples.to(device)

        targets = [{k: v.to(device) if hasattr(v, "to") else v for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=args.amp):
            if need_tgt_for_training:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)

            loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_value = sum(loss_dict_reduced_scaled.values())
        metric_logger.update(loss=loss_value) #**loss_dict_reduced_scaled,**loss_dict_reduced_unscaled
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)

        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        
        if args.dataset_file == 'coco':
            res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        
        if evaluator is not None:
            evaluator.update(res)

        if panoptic_evaluator is not None:
            res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
            for i, target in enumerate(targets):
                image_id = target["image_id"].item()
                file_name = f"{image_id:012d}.png"
                res_pano[i]["image_id"] = image_id
                res_pano[i]["file_name"] = file_name

            panoptic_evaluator.update(res_pano)

        _cnt += 1
        if args.debug:
            if _cnt % 300 == 0:
                print("BREAK!"*5)
                break

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if evaluator is not None:
        evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # # accumulate predictions from all images
    if evaluator is not None and args.dataset_file == 'coco':
        evaluator.accumulate()
        evaluator.summarize()
        
    panoptic_res = None
    if panoptic_evaluator is not None:
        panoptic_res = panoptic_evaluator.summarize()
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    if evaluator is not None:
        if args.dataset_file == 'coco':
            if 'bbox' in postprocessors.keys():
                stats['coco_eval_bbox'] = evaluator.coco_eval['bbox'].stats.tolist()

                COCO_METRICS = [
                    "mAP", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
                    "AR@1", "AR@10", "AR@100", "AR_small", "AR_medium", "AR_large"
                ]
                
                coco_stats = evaluator.coco_eval['bbox'].stats
                mAP = float(coco_stats[0])

                if utils.is_main_process():
                    columns = ["loss"] + COCO_METRICS
                    row = [float(loss_value)] + [float(v) for v in coco_stats]

                    table = wandb.Table(columns=columns, data=[row])
                    wandb.log({table_name: table})

            if 'segm' in postprocessors.keys():
                stats['coco_eval_masks'] = evaluator.coco_eval['segm'].stats.tolist()

    if panoptic_res is not None:
        stats['PQ_all'] = panoptic_res["All"]
        stats['PQ_th'] = panoptic_res["Things"]
        stats['PQ_st'] = panoptic_res["Stuff"]

    return