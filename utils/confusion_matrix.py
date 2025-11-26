#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Created on 08/02/2024 16:52:56

@author: prdvanderwal
"""

# imports
import os
import wandb
import cv2
import argparse

import torch
import wandb
import pytorch_lightning as pl
import torchvision.transforms as T
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassAccuracy

import torch.distributed as dist

from project.trainers import get_module_class
from project.trainers.base_module import *
from project.dsets import get_dataset, get_c_dataset, get_r_dataset
from project.models.image_classification import get_model
from utils import MyWandBLogger, get_standard_transforms, build_augmentations, make_attack, get_best_ckpt


def is_master_process():
    """Check if the current process is the master process."""
    return not dist.is_initialized() or dist.get_rank() == 0


def create_heatmap(config, cm, seed, name, vmin, vmax):
    # Plot the confusion matrix using matplotlib
    plt.figure(figsize=(20, 20))

    sns.heatmap(cm, xticklabels=range(200), yticklabels=range(200), cmap="RdBu_r", annot=False, fmt='g',
                square=True, center=0, vmin=vmin, vmax=vmax)
    plt.xticks(fontsize=6)  # Adjust the font size here
    plt.yticks(fontsize=6)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title(f'Diff. Confusion Matrix {name}', fontsize=20)
    plt.tight_layout()

    # Save the plot as a png file
    plt.savefig(f"diff_confusion_matrix_{config.model_name}_{seed}.png")
    plt.close()

    # Log the confusion matrix image to wandb
    wandb.log({f"diff_{config.model_name}_{name}": wandb.Image(
        f"diff_confusion_matrix_{config.model_name}_{seed}.png",
        caption=f'Seed: {seed}')})

def create_barchart(config, model_type, mca, seed, name, A=False):

    x_labels = np.arange(200)

    names = {'normal': 'Attention', 'negative': 'Negative Attention', 'combined': 'Negative Combined Attention'}

    palette = sns.color_palette()
    c1 = palette[0]
    c2 = palette[3]

    if A is not False:
        fig, axes = plt.subplots(2, 1, figsize=(20, 20))

        for row in range(2):
            ax = axes[row]
            if row == 0:
                sns.barplot(x=x_labels, y=mca, color=c1, alpha=0.3, label=names[str(model_type)], ax=ax)
                sns.barplot(x=x_labels, y=A, color=c2, alpha=1, label='Attention', ax=ax)
                ax.set_title(f'Classwise Accuracy {names[str(model_type)]} on {name[-11:]} | Foreground: Attention', fontsize=20)
                ax.set_xticks(np.arange(0, 200, step=1))
                ax.set_xticklabels(x_labels, rotation=90, fontsize=6)
                ax.set_xlabel('Class')
                ax.set_ylabel('Accuracy (%)')
            elif row == 1:
                sns.barplot(x=x_labels, y=A, color=c2, alpha=0.3, label='Attention', ax=ax)
                sns.barplot(x=x_labels, y=mca, color=c1, alpha=1, label=names[str(model_type)], ax=ax)
                ax.set_title(f'Classwise Accuracy {names[str(model_type)]} on {name[-11:]} | Foreground: {names[str(model_type)]}', fontsize=20)
                ax.set_xticks(np.arange(0, 200, step=1))
                ax.set_xticklabels(x_labels, rotation=90, fontsize=6)
                ax.set_xlabel('Class')
                ax.set_ylabel('Accuracy (%)')

        plt.legend()
        plt.tight_layout()

        # Save the plot as a png file
        plt.savefig(f"Classwise_accuracy_{config.model_name}_{seed}.png")
        plt.close()
    else:
        plt.figure(figsize=(20, 10))
        sns.barplot(x=x_labels, y=mca, color=c1, alpha=1, label=names[str(model_type)])
        plt.xlabel('Class')
        plt.ylabel('Accuracy (%)')
        plt.title(f'Classwise Accuracy {names[str(model_type)]} on {name[-11:]}', fontsize=20)
        plt.xticks(ticks=np.arange(0, 200, step=1), rotation=90, fontsize=6)
        plt.yticks(fontsize=6)
        plt.tight_layout()
        plt.legend()
        # Save the plot as a png file
        plt.savefig(f"Classwise_accuracy_{config.model_name}_{seed}.png")
        plt.close()

    # Log the confusion matrix image to wandb
    wandb.log({f"cwa_{config.model_name}_{name}": wandb.Image(
        f"Classwise_accuracy_{config.model_name}_{seed}.png",
        caption=f'Seed: {seed}')})


def main(config):

    if torch.cuda.is_available():
        print("GPU available")

    run_id = None if 'run_id' not in config else config.run_id

    # Reproducability settings
    torch.use_deterministic_algorithms(True, warn_only=True)
    pl.seed_everything(config.seed, workers=True)

    if is_master_process():
        wandb.login(key=config.api_key)
        wandb.init(name=config.run_name,
                   project=config.project,
                   id=run_id,
                   allow_val_change=True,
                   dir=config.wandb_dir)

    trainer = pl.Trainer(
        logger=MyWandBLogger(experiment=wandb.run, log_model=True) if is_master_process() else False,
        accelerator="gpu",
        precision=16,
        devices=1,
        max_epochs=config.epochs,
        deterministic=True,
        num_sanity_val_steps=0,
        benchmark=False,
        enable_progress_bar=True
    )

    if trainer.global_rank == 0:
        wandb.config.update(config.to_dict())

    dataset_class = get_dataset(config.dataset)
    img_sz = dataset_class.image_size
    num_classes = dataset_class.num_classes

    # dataset
    normalise_transform = T.Normalize(mean=dataset_class.mean, std=dataset_class.std)
    test_transform, train_transform = get_standard_transforms(config.dataset, img_sz, config.enable_aug.premix)
    using_wrapper = config.enable_aug.use_augmix

    # Load datasets
    t_dset, v_dset = [
        dataset_class(root=config.data_dir, train=train, transform=transform)
        for train, transform in [
            (True, None if using_wrapper else train_transform), (False, test_transform)
        ]
    ]

    t_dset, train_aug, val_aug = build_augmentations(t_dset, config, img_sz, train_transform)

    t_dl, v_dl = [
        DataLoader(
            dset, batch_size=config.batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True,
            persistent_workers=True
        )
        for dset, num_workers, shuffle in [(t_dset, 12, True), (v_dset, 4, False)]
    ]

    r_dataset_class = get_r_dataset(config.dataset)
    r_s_dst = r_dataset_class(
        config.data_r_dir, transform=test_transform
    )

    r_s_loader = DataLoader(
        r_s_dst,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    cm = {}
    mca = {}

    for model_type in ['normal', 'negative', 'combined']:
        cm[model_type] = {}
        mca[model_type] = {}

        if model_type == 'combined':
            config.model = 'vit_lite_7_7_224_combined_negative'
        elif model_type == 'negative':
            config.model = 'vit_lite_7_7_224_negative'

        model_class = get_model(config.dataset, config.model)
        model = model_class(num_classes=num_classes)

        # create a training_module
        training_module = get_module_class(config)(
            config=config,
            num_classes=num_classes, model=model,
            train_aug=train_aug, val_aug=val_aug, normalisation=normalise_transform,
            attack=None,
        )

        for seed in config.seeds:
            cm[model_type][seed] = {}
            mca[model_type][seed] = {}

            # Define checkpoint path and load the state_dict
            ckpt_path = config.path + '/s' + str(seed) + '/' + model_type + '.ckpt'
            training_module.load_state_dict(torch.load(ckpt_path)['state_dict'])

            cm[model_type][seed]['clean'], mca[model_type][seed]['clean'] = training_module.confusion_matrix(v_dl, name=f'Dataset: IN200 (val)')
            cm[model_type][seed]['R'], mca[model_type][seed]['R'] = training_module.confusion_matrix(r_s_loader, name=f'Dataset: IN200-R')

            if model_type == 'normal':
                create_barchart(config, model_type, mca[model_type][seed]['clean'], seed=seed, name=f'{model_type}_Dataset: IN200 (val)')
                create_barchart(config, model_type, mca[model_type][seed]['R'], seed=seed, name=f'{model_type}_Dataset: IN200-R    ')
            else:
                create_barchart(config, model_type, mca[model_type][seed]['clean'], seed=seed, name=f'{model_type}_Dataset: IN200 (val)', A=mca['normal'][seed]['clean'])
                create_barchart(config, model_type, mca[model_type][seed]['R'], seed=seed, name=f'{model_type}_Dataset: IN200-R    ', A=mca['normal'][seed]['R'])

        # for seed in config.seeds:
        # diff_NA = cm['negative'][seed]['clean'] - cm['normal'][seed]['clean']
        # diff_NC = cm['combined'][seed]['clean'] - cm['normal'][seed]['clean']
        # diff_NA_R = cm['negative'][seed]['R'] - cm['normal'][seed]['R']
        # diff_NC_R = cm['combined'][seed]['R'] - cm['normal'][seed]['R']
        #
        # create_heatmap(config, diff_NA, seed, name=' NA - A | Dataset: IN200 (val)', vmin=-6, vmax=6)
        # create_heatmap(config, diff_NC, seed, name=' NC - A | Dataset: IN200 (val)', vmin=-6, vmax=6)
        # create_heatmap(config, diff_NA_R, seed, name=' NA - A | Dataset: IN200-R', vmin=-10, vmax=10)
        # create_heatmap(config, diff_NC_R, seed, name=' NC - A | Dataset: IN200-R', vmin=-10, vmax=10)

    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Negative-Attention')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--name', type=str, default=None, help='Experiment name')
    parser.add_argument('--max_epochs', type=int, default=None)
    parser.add_argument('--n_attention', action='store_true')
    parser.add_argument('--dataset', type=str, default='c10')
    parser.add_argument('--model_name', type=str, default='vit_tiny_4')
    parser.add_argument('--use_mix', action='store_true')
    parser.add_argument('--use_augmix', action='store_true')
    parser.add_argument('--path', type=str, default=None)
    parser.add_argument('--r_dataset', action='store_true')
    parser.add_argument('--dataset_dir', default=None)
    parser.add_argument('--dataset_r_dir', type=str, default=None)
    parser.add_argument('--wandb_dir', type=str, default=None)
    parser.add_argument('--plot_names', type=str, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--model_type', type=str, default='normal')

    # Parse the command-line arguments
    args = parser.parse_args()

    if args.n_attention:
        args.model_name += '_negative'

    from pprint import pprint
    from config_utils import ConfigBuilder

    _config_params = [
        {
            'ds': args.dataset, 'm': args.model_name, 'use_jsd': False,
            'use_prime': False, 'use_augmix': args.use_augmix, 'in_mix': False, 'use_mix': args.use_mix,
            'use_fourier': False, 'use_apr': False, 'attack': None, 'min_str': 0., 'mean_str': 10.,
        },
        #  Space for config params as shown in the example snippet
    ]

    for i, _config_param in enumerate(_config_params):
        _config = ConfigBuilder.build(**_config_param)
        _config.num_workers = 6
        _config.project = "Negative-Attention"
        _config.api_key = "27656ca0b0297d3f09e317d7a47bd97275cc33a1"
        _config.seed = args.seed
        _config.accelerator = "gpu"
        _config.num_classes = 10
        _config.run_id = wandb.util.generate_id()

        if args.name:
            _config.name = args.name
        else:
            _config.name = f'm{args.model_name}_s{args.seed}'

        if args.dataset_dir is not None:
            _config.data_dir = os.path.join('../../../', args.dataset_dir)
        if args.dataset_r_dir is not None:
            _config.data_r_dir = os.path.join('../../../', args.dataset_r_dir)

        if args.max_epochs:
            _config.max_epochs = args.max_epochs

        _config.n_attention = args.n_attention
        _config.wandb_dir = args.wandb_dir
        _config.plot_names = args.plot_names
        _config.seeds = args.seeds
        _config.model_type = args.model_type
        _config.model_name = args.model_name

        if args.path:
            _config.path = args.path

        if args.r_dataset:
            _config.r_dataset = args.r_dataset

        _weights = None

        pprint(_config.to_dict())
        main(_config)
