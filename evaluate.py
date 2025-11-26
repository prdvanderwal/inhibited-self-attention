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

# from torch.utils.data import DataLoader
# from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, ModelSummary
# import torchvision.transforms as T
#
#
# from utils import MyWandBLogger, get_standard_transforms
# from src.cct_lightning import *
# from dsets import get_dataset, get_c_dataset
# from models.cct import *

import torch
import wandb
import pytorch_lightning as pl
import torchvision.transforms as T
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from torchmetrics.classification import MulticlassConfusionMatrix

import torch.distributed as dist

from project.trainers import get_module_class
from project.trainers.base_module import *
from project.dsets import get_dataset, get_c_dataset, get_r_dataset
from project.models.image_classification import get_model
from utils import MyWandBLogger, get_standard_transforms, build_augmentations, make_attack, get_best_ckpt


def is_master_process():
    """Check if the current process is the master process."""
    return not dist.is_initialized() or dist.get_rank() == 0


def main(config, weights=None):
    ################################# Added for DL #########################################
    if torch.cuda.is_available():
        print("GPU available")

    run_id = None if 'run_id' not in config else config.run_id

    # Reproducability settings
    torch.use_deterministic_algorithms(True, warn_only=True)
    pl.seed_everything(config.seed, workers=True)

    # # Login at wandb
    # wandb.login(key=config.api_key)
    #
    #
    # checkpoint_path = config.path
    #
    # logger = MyWandBLogger(project=config.project, name=config.name)
    # logger.experiment
    #
    # #
    # # # create learning rate logger
    # # lr_logger = LearningRateMonitor(logging_interval="epoch")
    # #
    # # # # Init trainer
    # trainer = pl.Trainer(
    #     logger=logger,
    #     # callbacks=[lr_logger, model_checkpoint, ModelSummary(max_depth=-1)],
    #     # log_every_n_steps=50,
    #     accelerator="gpu",
    #     devices=1,
    #     deterministic=True,
    #     enable_progress_bar=True,
    #     max_epochs=config.epochs,
    # )
    if is_master_process():
        wandb.login(key=config.api_key)
        wandb.init(name=config.run_name,
                   project=config.project,
                   id=run_id,
                   allow_val_change=True,
                   dir=config.wandb_dir,
                   tags=config.wandb_tags)

        # dist.barrier()

    trainer = pl.Trainer(
        logger=MyWandBLogger(experiment=wandb.run, log_model=True) if is_master_process() else False,
        accelerator="gpu",
        precision=16,
        devices=1,
        strategy=config.strategy,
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

    model_class = get_model(config.dataset, config.model)
    model = model_class(num_classes=num_classes)

    if config.dataset == 'sun397':

            t_dset = dataset_class(config=config, root=config.data_dir, train=True,
                                    transform=None if using_wrapper else train_transform)
            v_dset = dataset_class(config=config, root=config.data_dir, val=True, transform=test_transform)
            test_dset = dataset_class(config=config, root=config.data_dir, test=True, transform=test_transform)

    elif config.dataset == 'in':
        full_dataset = dataset_class(config=config, root=config.data_dir, train=True,
                                        transform=None if using_wrapper else train_transform,
                                        val_transform=test_transform, split=True)
        t_dset = full_dataset.train_dataset
        v_dset = full_dataset.val_dataset
        test_dset = dataset_class(config=config, root=config.data_dir, train=False, transform=test_transform)

    else:
        t_dset, v_dset = [
            dataset_class(root=config.data_dir, train=train, transform=transform)
            for train, transform in [
                (True, None if using_wrapper else train_transform), (False, test_transform)
            ]
        ]
        test_dset = v_dset
    print(f'We have {len(t_dset)} training samples.\n'
            f'We have {len(v_dset)} validation samples.\n')

    t_dset, train_aug, val_aug = build_augmentations(t_dset, config, img_sz, train_transform)
    # attack = make_attack(config, dataset_class)

    t_dl, v_dl = [
        DataLoader(
            dset, batch_size=config.batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True,
            persistent_workers=True
        )
        for dset, num_workers, shuffle in [(t_dset, 12, True), (v_dset, 4, False)]
    ]

    # create a training_module
    training_module = get_module_class(config)(
        config=config,
        num_classes=num_classes, model=model,
        train_aug=train_aug, val_aug=val_aug, normalisation=normalise_transform,
        attack=None,
    )

    if not config.r_dataset:
        test_accs = cc_test(training_module, config, test_transform, v_dl, severities=(1, 2, 3, 4, 5))
        # take the average of the test nested test accuracies dictionary except for the clean test accuracy
        avg_test_acc = sum(
            [
                sum([acc for acc in test_accs[corruption].values()]) / len(test_accs[corruption])
                for corruption in test_accs if corruption != 'clean'
            ]
        ) / (len(test_accs) - 1)
        wandb.log({'corr_acc': avg_test_acc})

    else:
        r_test(training_module, config, test_transform, v_dl, config.seeds)

    wandb.finish()


def cc_test(training_module, config, test_transform, val_loader, severities=(4,)):
    test_accs = {}

    # requires the best model checkpoint to be saved locally already
    ckpt_path = config.path

    training_module.load_state_dict(torch.load(ckpt_path)['state_dict'])

    clean_test_log = training_module.manual_test(val_loader, name='clean'.ljust(25))
    my_table = wandb.Table(columns=["corruption", "severity", "accuracy"])
    second_table = wandb.Table(columns=["corruption", "accuracy"])

    my_table.add_data("clean", 0, clean_test_log['val_acc'])
    test_accs['clean'] = {
        0: clean_test_log['val_acc']
    }

    c_dataset_class = get_c_dataset(config.dataset)

    for corruption in c_dataset_class.corruptions:
        for severity in severities:
            c_s_dst = c_dataset_class(
                config.data_dir, transform=test_transform, severity=severity, corruption=corruption
            )

                # Access the valid files
            valid_files = c_s_dst.valid_files

            # Create a new dataset with only the valid files
            valid_dataset = c_dataset_class(root=config.data_dir, valid_files=valid_files, transform=test_transform)

            c_s_loader = DataLoader(
                valid_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                pin_memory=True,
            )

            c_s_log = training_module.manual_test(c_s_loader, name=f'{corruption}_{severity}'.ljust(25))

            my_table.add_data(corruption, severity, c_s_log['val_acc'])
            test_accs[corruption] = test_accs.get(corruption, {})
            test_accs[corruption][severity] = c_s_log['val_acc']

    wandb.log({'corruption_table': my_table})

    second_table.add_data('clean', clean_test_log['val_acc'])
    for corruption in test_accs.keys():
        if corruption != 'clean:':
            corr_acc = sum([acc for acc in test_accs[corruption].values()]) / len(test_accs[corruption])
            second_table.add_data(corruption, corr_acc)

    wandb.log({'Corruption_acc_table': second_table})

    return test_accs


def r_test(training_module, config, test_transform, val_loader, seeds, diff_confusion=False):
    def create_heatmap(config, cm, seed, name):
        # Plot the confusion matrix using matplotlib
        plt.figure(figsize=(20, 20))

        sns.heatmap(cm, xticklabels=range(200), yticklabels=range(200), cmap="viridis", annot=False, fmt='g',
                    square=True, center=0)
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
        wandb.log({f"diff_{self.config.model_name}_{name}": wandb.Image(
            f"diff_confusion_matrix_{self.config.model_name}_{seed}.png",
            caption=f'Seed: {seed}')})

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

    my_table = wandb.Table(
        columns=["Dataset", "Avg. top-1 (std.)", "Avg. top-3 (std.)", "Avg. top-5 (std.)"])

    log = {'clean': {'1': [], '3': [], '5': []}, 'R': {'1': [], '3': [], '5': []}}

    for seed in seeds:

        # Define checkpoint path and load the state_dict
        ckpt_path = config.path + '/s' + str(seed) + '/' + config.model_type + '.ckpt'
        training_module.load_state_dict(torch.load(ckpt_path)['state_dict'])

        if diff_confusion:
            cm_A, cm_NA, cm_NC = training_module.confusion_matrix(val_loader, name='Dataset: IN200 (val)')
            cm_A_R, cm_NA_R, cm_NC_R = training_module.confusion_matrix(r_s_loader, name='Dataset: IN200 (val)')

            diff_NA = cm_NA - cm_A
            diff_NC = cm_NC - cm_A
            diff_NA_R = cm_NA_R - cm_A_R
            diff_NC_R = cm_NC_R - cm_A_R

            create_heatmap(config, diff_NA, seed, name=' NA - A | Dataset: IN200 (val)')
            create_heatmap(config, diff_NC, seed, name=' NC - A | Dataset: IN200 (val)')
            create_heatmap(config, diff_NA_R, seed, name=' NA - A | Dataset: IN200-R')
            create_heatmap(config, diff_NC_R, seed, name=' NC - A | Dataset: IN200-R')

        else:
            clean_acc = training_module.manual_test(val_loader, name='Dataset: IN200 (val)', seed=seed)
            R_acc = training_module.manual_test(r_s_loader, name=f'Dataset: IN200-R', seed=seed)

            for i in ['1', '3', '5']:
                log['clean'][i].append(clean_acc[f'top_{i}'])
                log['R'][i].append(R_acc[f'top_{i}'])

    if not diff_confusion:

        my_table.add_data('Normal dataset', f"{np.mean(log['clean']['1'])} ({np.std(log['clean']['1'])})",
                          f"{np.mean(log['clean']['3'])} ({np.std(log['clean']['3'])})",
                          f"{np.mean(log['clean']['5'])} ({np.std(log['clean']['5'])})")
        my_table.add_data('R dataset', f"{np.mean(log['R']['1'])} ({np.std(log['R']['1'])})",
                          f"{np.mean(log['R']['3'])} ({np.std(log['R']['3'])})",
                          f"{np.mean(log['R']['5'])} ({np.std(log['R']['5'])})")

        wandb.log({'corruption_table': my_table})
    return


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
    parser.add_argument('--r_dataset', action='store_true', default=False)
    parser.add_argument('--dataset_dir', default=None)
    parser.add_argument('--dataset_r_dir', type=str, default=None)
    parser.add_argument('--dataset_c_dir', type=str, default=None)
    parser.add_argument('--wandb_dir', type=str, default=None)
    parser.add_argument('--plot_names', type=str, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--model_type', type=str, default='normal')
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)
    parser.add_argument('--devices', type=int, default=1)
    parser.add_argument('--premix', type=str, default='')


    # Parse the command-line arguments
    args = parser.parse_args()

    if args.n_attention:
        args.model_name += '_negative'

    from pprint import pprint
    from config_utils import ConfigBuilder

    _config_params = [
        {
            'ds': args.dataset, 'm': args.model_name, 'use_jsd': False,
            'use_prime': False, 'use_augmix': args.use_augmix, 'in_mix': False, 'use_mix': args.use_mix, 'premix': args.premix,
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

        if args.dataset_dir is not None:
            _config.data_dir = os.path.join('../../../', args.dataset_dir)
        if args.dataset_r_dir is not None:
            _config.data_r_dir = os.path.join('../../../', args.dataset_r_dir)

        _config.n_attention = args.n_attention
        _config.wandb_dir = args.wandb_dir
        _config.plot_names = args.plot_names
        _config.seeds = args.seeds
        _config.model_type = args.model_type
        _config.model_name = args.model_name
        _config.r_dataset = args.r_dataset
        _config.wandb_tags = args.wandb_tags
        _config.devices = args.devices

        if args.path:
            _config.path = args.path

        _weights = None

        pprint(_config.to_dict())
        main(_config, _weights)
