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
from utils import MyWandBLogger, get_standard_transforms, build_augmentations, make_attack, get_best_ckpt, filter_dataset
from config_utils import ConfigBuilder

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*Casting complex values to real discards.*")


def monitor_gpu():
    print(torch.cuda.memory_summary(device=None, abbreviated=False))
    print('---')

def is_master_process():
    """Check if the current process is the master process."""
    return not dist.is_initialized() or dist.get_rank() == 0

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

    # Get dataset class and extract attributes
    dataset_class = get_dataset(config.dataset)
    if config.image_surround:
        dataset_class = get_s_dataset(config.dataset)

    img_sz = dataset_class.image_size
    num_classes = dataset_class.num_classes

    # Get normalization
    normalise_transform = T.Normalize(mean=dataset_class.mean, std=dataset_class.std)

    # Get standard transforms (resize/center-crop)
    test_transform, train_transform = get_standard_transforms(config.dataset, img_sz, config.enable_aug.premix)
    using_wrapper = config.enable_aug.use_augmix

    # Get model class from config and load model
    model_class = get_model(config.dataset, config.model)
    model = model_class(num_classes=num_classes)

    # Load dataset 
    #TODO: create a dataloader for all datasets.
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

    # Apply augmentations
    t_dset, train_aug, val_aug = build_augmentations(t_dset, config, img_sz, train_transform)

    # Create dataloaders
    t_dl, v_dl = [
        DataLoader(
            dset, batch_size=config.batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True,
            persistent_workers=True
        )
        for dset, num_workers, shuffle in [(t_dset, 8, True), (v_dset, 4, False)]
    ]
    print(f'len t_dl: {len(t_dl)}\n'
          f'len v_dl: {len(v_dl)}')

    # Create a training_module
    training_module = get_module_class(config)(
        config=config,
        num_classes=num_classes, model=model,
        train_aug=train_aug, val_aug=val_aug, normalisation=normalise_transform,
        attack=None, 
    )

    # Print config details
    pprint(
        {
            'config': config.to_dict(),
            'train_transform': train_transform,
            'test_transform': test_transform,
            'train_aug': train_aug,
            'val_aug': val_aug,
            'normalise_transform': normalise_transform,
            'using_mix': config.enable_aug.use_mix,
        }
    )

    # Train the model
    trainer.fit(training_module, train_dataloaders=t_dl, val_dataloaders=v_dl)

    # logging.basicConfig(
    # format="%(levelname)s:%(asctime)s %(message)s",
    # level=logging.INFO,
    # datefmt="%Y-%m-%d %H:%M:%S",
    # )
    # logger: logging.Logger = logging.getLogger(__name__)
    # logger.setLevel(level=logging.INFO)

    # TIME_FORMAT_STR: str = "%b_%d_%H_%M_%S"


    # # Prefix for file names.
    # host_name = socket.gethostname()
    # timestamp = datetime.now().strftime(TIME_FORMAT_STR)
    # file_prefix = f"{host_name}_{timestamp}"

    # num_gpus = torch.cuda.device_count()
    
    # for device_id in range(num_gpus):
    #     # Set the current device
    #     torch.cuda.set_device(device_id)
        
    #     try:
    #         # Prepare file name for snapshot
    #         file_name = f"{file_prefix}_gpu{device_id}.pickle"
            
    #         # Dump the snapshot for the current GPU device
    #         torch.cuda.memory._dump_snapshot(file_name)
    #         print(f"Saved snapshot for GPU {device_id} to {file_name}")
    #     except Exception as e:
    #         logger.error(f"Failed to capture memory snapshot {e}")

    # logger.info("Stopping snapshot record_memory_history")
    # torch.cuda.memory._record_memory_history(enabled=None)


    # Evaluate the model by creating a testloader and call the test step
    test_dl = DataLoader(test_dset, batch_size=config.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_acc = trainer.test(ckpt_path="best", dataloaders=test_dl)
    print(f'Test Accuracy: {test_acc}')

    # Finish logging to WandB
    wandb.finish()


def cc_test(training_module, config, test_transform, val_loader, severities=(4,)):
    test_accs = {}

    # requires the best model checkpoint to be saved locally already
    ckpt_path = os.path.join(wandb.run.dir, 'model_best.ckpt')

    training_module.load_state_dict(torch.load(ckpt_path)['state_dict'])

    clean_test_log = training_module.manual_test(val_loader, name='clean'.ljust(25))
    my_table = wandb.Table(columns=["corruption", "severity", "accuracy"])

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

            c_s_loader = DataLoader(
                c_s_dst,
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

    return test_accs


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
        _config.num_classes = 200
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
