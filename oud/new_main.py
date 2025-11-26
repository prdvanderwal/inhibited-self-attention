# Imports
import os
import warnings
import argparse
import socket
import logging
from datetime import datetime, timedelta

from pprint import pprint
from functools import partial
from sklearn.model_selection import train_test_split
import wandb

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import torchvision.transforms as T
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from project.trainers import get_module_class
from project.dsets import get_dataset, get_c_dataset, get_sun_dataset, get_s_dataset
from project.models.image_classification import get_model
from utils import MyWandBLogger, get_standard_transforms, get_best_ckpt
from config_utils import ConfigBuilder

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
from transforms import TFInceptionCrop, RandAugment17

import wandb



warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*Casting complex values to real discards.*")


def monitor_gpu():
    print(torch.cuda.memory_summary(device=None, abbreviated=False))
    print('---')

def is_master_process():
    """Check if the current process is the master process."""
    return not dist.is_initialized() or dist.get_rank() == 0


mixup = v2.MixUp(alpha=0.2, num_classes=1000)

def collate(batch):
    return mixup(*torch.utils.data.default_collate(batch))

def main(config):

    # Seed for reproducability
    pl.seed_everything(config.seed, workers=True)

    # Strategy and device settings (ddp/auto and # gpu's)
    strategy = config.strategy
    devices = config.devices

    # Only log to WandB for main process
    if is_master_process():
        wandb.login(key=config.api_key)
        wandb.init(name=config.run_name,
                   project=config.project,
                   id=config.run_id,
                   allow_val_change=True,
                   dir=config.wandb_dir,
                   tags=config.wandb_tags)

    # Create trainer object with all settings.
    trainer = pl.Trainer(
        logger=MyWandBLogger(experiment=wandb.run, log_model=True) if is_master_process() else False,
        callbacks=[
            ModelCheckpoint(
                dirpath=wandb.run.dir,
                filename='model_best',
                monitor='val_acc', mode='max', save_top_k=1, save_last=True,
            ),
            ModelCheckpoint(
                dirpath=wandb.run.dir,
                filename='model_current',  # Single checkpoint file (will be overwritten each epoch)
                save_top_k=1,  # Keep only the most recent checkpoint
                every_n_epochs=1,  # Save at the end of every epoch
                save_weights_only=False,  # Save the full model state
                monitor=None  # Don't monitor any metric; save every epoch
            ),
            LearningRateMonitor(logging_interval='step', log_momentum=True),
        ],
        accelerator="gpu",
        precision="16",
        strategy=strategy,
        devices=devices,
        max_epochs=config.epochs,
        deterministic=True,
        num_sanity_val_steps=0,
        gradient_clip_val=config.grad_clip,
        accumulate_grad_batches=config.batch_accumulation,
        benchmark=False,
        enable_progress_bar=False
    )

    # Update the config for the trainer on the main thread
    if trainer.global_rank == 0:
        wandb.config.update(config.to_dict())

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
    inception_crop = TFInceptionCrop

    #v2.RandomResizedCrop if args.torchvision_inception_crop else 

    train_transform = v2.Compose([
            v2.ToImage(),
            inception_crop(224, scale=(0.05, 1.0)),
            v2.RandomHorizontalFlip(),
            randaug,
            v2.ToDtype(torch.float32, scale=True),
            value_range,
        ])
    
    test_transform = v2.Compose([
            v2.ToImage(),
            v2.Resize(256),
            v2.CenterCrop(224),
            v2.ToDtype(torch.float32, scale=True),
            value_range,
        ])

    dataset_class = get_dataset('in')
    train_dataset = dataset_class(config=config, root=config.data_dir, train=True,
                                    transform=train_transform,
                                    val_transform=test_transform, split=False)
    print(f'len train_dataset: {len(train_dataset)}')
    val_dataset = dataset_class(config=config, root=config.data_dir, train=False, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=8, pin_memory=True,
        collate_fn=collate, drop_last=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=8, pin_memory=True,)

    img_sz = dataset_class.image_size
    num_classes = dataset_class.num_classes


    # Get model class from config and load model
    model_class = get_model(config.dataset, config.model)
    model = model_class()

   

    # Create a training_module
    training_module = get_module_class(config)(
        config=config,
        num_classes=num_classes, model=model
    )

    # Print config details
    pprint(
        {
            'config': config.to_dict(),
            'train_transform': train_transform,
            'test_transform': test_transform,
        }
    )

    # Train the model
    trainer.fit(training_module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # # Evaluate the model by creating a testloader and call the test step
    # test_dl = DataLoader(test_dset, batch_size=config.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    # test_acc = trainer.test(ckpt_path="best", dataloaders=test_dl)
    # print(f'Test Accuracy: {test_acc}')

    # Finish logging to WandB
    wandb.finish()



if __name__ == '__main__':

    os.environ["WANDB__SERVICE_WAIT"] = "300"

    parser = argparse.ArgumentParser(description='Negative-Attention')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--name', type=str, default=None, help='Experiment name')
    parser.add_argument('--max_epochs', type=int, default=None)
    parser.add_argument('--n_attention', action='store_true')
    parser.add_argument('--dataset', type=str, default='c10')
    parser.add_argument('--model_name', type=str, default='vit_tiny_4')
    parser.add_argument('--use_mix', action='store_true')
    parser.add_argument('--use_augmix', action='store_true')
    parser.add_argument('--samples_per_class', default=None, type=int)
    parser.add_argument('--dataset_dir', type=str, default=None)
    parser.add_argument('--wandb_dir', type=str, default=None)
    parser.add_argument('--accelerator', type=str, default="gpu")
    parser.add_argument('--devices', type=int, default=1)
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)
    parser.add_argument('--image_surround', action='store_true')
    parser.add_argument('--premix', type=str, default='')

    # Parse the command-line arguments
    args = parser.parse_args()

    # Change model name in case of negative attention
    if args.n_attention:
        args.model_name += '_negative'

    # Just config params for a single experiment
    _config_params = [
        {
            'ds': args.dataset, 'm': args.model_name, 'use_jsd': False,
            'use_prime': False, 'use_augmix': args.use_augmix, 'in_mix': False, 'use_mix': args.use_mix, 'premix': args.premix,
            'use_fourier': False, 'use_apr': False, 'attack': None, 'min_str': 0., 'mean_str': 10.,
        },
    ]

    for i, _config_param in enumerate(_config_params):
        _config = ConfigBuilder.build(**_config_param)

        _config.num_workers = 12
        _config.project = "Negative-Attention"
        _config.api_key = "27656ca0b0297d3f09e317d7a47bd97275cc33a1"
        _config.seed = args.seed
        _config.accelerator = "gpu"
        _config.num_classes = 1000
        _config.run_id = wandb.util.generate_id()

        _config.n_attention = args.n_attention
        _config.samples_per_class = args.samples_per_class
        _config.wandb_dir = args.wandb_dir
        _config.accelerator = args.accelerator
        _config.name = args.name
        _config.devices = args.devices
        _config.wandb_tags = args.wandb_tags
        _config.image_surround = args.image_surround

        # Get dataset from scratch partition
        if args.dataset_dir is not None:
            _config.data_dir = os.path.join('../../../', args.dataset_dir)

    pprint(_config.to_dict())
    main(_config)
