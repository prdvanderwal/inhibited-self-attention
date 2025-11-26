import socket
from datetime import datetime, timedelta
import torch
import torchmetrics
import pytorch_lightning as pl
import torch.nn.functional as F
import torch.distributed as dist
import torchvision.transforms as T
import gc
import sys
import random

import wandb
from tqdm.auto import tqdm

from project.augs import get_mixup_cutmix
from project.augs.mix.mixup import RandomMixUp
from project.trainers.utils import init_optims_from_config
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassAccuracy
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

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

import ml_collections

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

import torchvision.datasets as datasets
import torchvision.models as models
from torchvision.transforms import v2
from torch.utils.data import Subset

def print_gpu_memory():
    print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print(f"Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

class Identity(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, *args):
        if len(args) > 0:
            return x, *args
        else:
            return x


def make_cutmix_mixup(config, num_classes):
    if config.enable_aug.use_mix:
        print("Using Mixup and Cutmix")
        if config.dataset in ['in', 'in100', 'in200']:
            mix_up_alpha = 0.2
        else:
            if 'cct' in config.model:
                mix_up_alpha = 0.8
            else:
                mix_up_alpha = 1.0
        return get_mixup_cutmix(
            mixup_alpha=mix_up_alpha, cutmix_alpha=1.0, num_categories=num_classes
        )
    else:
        return Identity()


class JSDLoss(torch.nn.Module):

    def __init__(self, lambda_=10.):
        super().__init__()
        self.lambda_ = lambda_
        self.criterion = torch.nn.CrossEntropyLoss()

    def forward(self, logits_clean, logits_aug, logits_adv, target):
        loss_clean = self.criterion(logits_clean, target)
        p_clean, p_aug1, p_aug2 = (
            F.softmax(logits_clean, dim=1),
            F.softmax(logits_adv, dim=1),
            F.softmax(logits_aug, dim=1)
        )
        p_mixture = torch.clamp((p_clean + p_aug1 + p_aug2) / 3., 1e-7, 1).log()
        loss_cst = self.lambda_ * (
                F.kl_div(p_mixture, p_clean, reduction='batchmean') +
                F.kl_div(p_mixture, p_aug1, reduction='batchmean') +
                F.kl_div(p_mixture, p_aug2, reduction='batchmean')
        ) / 3.

        return loss_clean, loss_cst


class BaseModule(pl.LightningModule):

    def __init__(self, config, num_classes, model, train_aug, val_aug, normalisation,attack=None,  **kwargs):
        super().__init__()
        self.config = config

        self.epoch_count = 0
        self.model = model
        self.train_criterion = torch.nn.CrossEntropyLoss()
        self.val_criterion = torch.nn.CrossEntropyLoss()
        self.num_classes = num_classes

        # self.mixer = make_cutmix_mixup(config, num_classes)
        self.mixer = RandomMixUp(p=0.2, num_classes=num_classes)
        self.val_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)

        if train_aug is None:
            train_aug = Identity()
        self.train_aug = train_aug

        if val_aug is None:
            val_aug = Identity()
        self.val_aug = val_aug

        self.normalisation = normalisation

        self.attack = attack

        self.test_accs = []

    def training_step(self, batch, batch_idx):

        x, y = batch

        x, y = self.mixer(self.train_aug(x), y)

        # forward pass
        y_hat = self.model(self.normalisation(x))

        # calculate loss
        loss = self.train_criterion(y_hat, y)

        # log loss
        self.log_train_metrics(loss, y_hat, y)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch

        # forward pass
        y_hat = self.model(self.normalisation(self.val_aug(x)))

        # calculate loss
        loss = self.val_criterion(y_hat, y)

        # log loss
        self.log('val_loss', loss, on_epoch=True, on_step=False, logger=True, sync_dist=True, prog_bar=False,
                 rank_zero_only=True)
        self.val_acc(y_hat, y)
        self.log('val_acc', self.val_acc, on_epoch=True, on_step=False, logger=True, prog_bar=True, sync_dist=True,
                 rank_zero_only=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        # forward pass
        y_hat = self.model(self.normalisation(self.val_aug(x)))
        acc = self.test_acc(y_hat, y)

        self.log('test_acc', acc, prog_bar=False, on_epoch=True, on_step=False)
        return {'test_acc': acc}

    def on_test_epoch_end(self):
        final_acc = self.test_acc.compute()
        # Log final aggregated metric
        self.log('final_test_acc', final_acc)
        return final_acc

    # def on_train_start(self):
    #     # Get a batch from the train dataloader
    #     sample_batch = next(iter(self.train_dataloader_test))
    #     images, labels = sample_batch

    #     images = self.train_aug(images) 
    

    #     random_index = random.randint(0, images.size(0))

    #     image_wandb = wandb.Image(images[random_index], caption="Sample training image")
    #     self.logger.experiment.log({f"train_image_{random_index}": image_wandb})

        # counter = 0
        # for image, label in zip(images,labels):
        #     if label == mode_val.item():
        #         # Log the image using WandB
        #         image_wandb = wandb.Image(image, caption="Sample training image")
        #         self.logger.experiment.log({f"train_image_{counter}": image_wandb})
        #         counter +=1
        # counter = 0
        # for img in images:
        #     # Log the image using WandB
        #     image_wandb = wandb.Image(img, caption="Sample training image")
        #     self.logger.experiment.log({f"train_image_{counter}": image_wandb})
        #     counter += 1
    

        # images = self.train_aug(images) 
        # counter = 0
        # for image in images:
        #     # Select the first image from the batch
        # # image = images[0]

        #     # Log the image using WandB
        #     image_wandb = wandb.Image(image, caption="Sample training image")
        #     self.logger.experiment.log({f"train_image_{counter}": image_wandb})
        #     counter +=1

    # def on_train_end(self):
    #     print(f'startomg cuda memory history...')
    #     torch.cuda.memory._record_memory_history(max_entries=100000)


    #     super().on_train_epoch_end()
    #     # Perform your action every 5 epochs
    #     print(f'Just completed epoch {self.current_epoch}')
    #     if (self.current_epoch + 1) % 2 == 0:
    #         print(f"Epoch {self.current_epoch + 1}: Executing custom logic.")

    #         def is_master_process():
    #             return not dist.is_initialized() or dist.get_rank() == 0


    #         if is_master_process():
    #             print(f'We are at the end of epoch {self.current_epoch}')

    #             TIME_FORMAT_STR: str = "%b_%d_%H_%M_%S"

    #             # Prefix for file names.
    #             host_name = socket.gethostname()
    #             timestamp = datetime.now().strftime(TIME_FORMAT_STR)
    #             file_prefix = f"{host_name}_{timestamp}"

    #             num_gpus = torch.cuda.device_count()
    #             for device_id in range(num_gpus):
    #                 # Set the current device
    #                 torch.cuda.set_device(device_id)
                    
    #                 try:
    #                     # Prepare file name for snapshot
    #                     file_name = f"{file_prefix}_gpu{device_id}_epoch{self.current_epoch}.pickle"
                        
    #                     # Dump the snapshot for the current GPU device
    #                     torch.cuda.memory._dump_snapshot(file_name)
    #                     print(f"Saved snapshot for GPU {device_id} to {file_name}")
    #                 except Exception as e:
    #                     print(f"Failed to capture memory snapshot {e}")


            # Insert your custom code here
    
    # def on_train_epoch_end(self):

    #     print('we are getting up to this point.')

    #     def is_master_process():
    #         return not dist.is_initialized() or dist.get_rank() == 0


    #     if is_master_process():
    #         print(f'We are at the end of epoch {self.current_epoch}')

    #         TIME_FORMAT_STR: str = "%b_%d_%H_%M_%S"

    #         # Prefix for file names.
    #         host_name = socket.gethostname()
    #         timestamp = datetime.now().strftime(TIME_FORMAT_STR)
    #         file_prefix = f"{host_name}_{timestamp}"

    #         num_gpus = torch.cuda.device_count()
    #         for device_id in range(num_gpus):
    #             # Set the current device
    #             torch.cuda.set_device(device_id)
                
    #             try:
    #                 # Prepare file name for snapshot
    #                 file_name = f"{file_prefix}_gpu{device_id}_epoch{self.current_epoch}.pickle"
                    
    #                 # Dump the snapshot for the current GPU device
    #                 torch.cuda.memory._dump_snapshot(file_name)
    #                 print(f"Saved snapshot for GPU {device_id} to {file_name}")
    #             except Exception as e:
    #                 print(f"Failed to capture memory snapshot {e}")


    def on_validation_end(self):
        print()

    def log_train_metrics(self, loss, y_hat, y):
        self.log(
            f'train_loss', loss,
            on_epoch=True, logger=True, sync_dist=True, rank_zero_only=True
        )
        return loss

    def configure_optimizers(self):
        return init_optims_from_config(self.config, self.model)

    def manual_test(self, test_loader=None, name='nunya', seed=88):
        """
        Validate after training an epoch

        :return: A log that contains information about validation
        """
        num_classes = self.num_classes
        self.model.to('cuda')
        device = next(self.model.parameters()).device
        self.test_acc.to(device)

        top_3 = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes, top_k=3).to(device)
        top_5 = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes, top_k=5).to(device)

        # # Initialize the confusion matrix metric
        # confusion_matrix = MulticlassConfusionMatrix(num_classes=200).to(device)

        test_loader_wrapped = tqdm(enumerate(test_loader), desc=f'Testing... {name}', total=len(test_loader))

        self.model.eval()

        with torch.no_grad():
            for batch_idx, (data, target) in test_loader_wrapped:
                data, target = data.to(device), target.to(device)

                data = self.normalisation(data)
                output = self.model(data)

                self.test_acc.update(output, target)
                top_3.update(output, target)
                top_5.update(output, target)
                # confusion_matrix.update(output, target)

                test_loader_wrapped.set_postfix(test_acc=f'{self.test_acc.compute().item():.3f}')

                # # Collect all predictions and targets for confusion matrix logging
                # all_preds.append(output.argmax(dim=1).cpu().numpy())
                # all_targets.append(target.cpu().numpy())

        # # Compute the confusion matrix
        # cm = confusion_matrix.compute().cpu().numpy()
        #
        # # Define min/max values for colorbar. Differs for validation and R dataset
        # vmin = 0
        # if 'val' in name:
        #     vmax = 50
        # else:
        #     vmax = 140
        #
        #
        # # Plot the confusion matrix using matplotlib
        # plt.figure(figsize=(20, 20))
        #
        # sns.heatmap(cm, xticklabels=range(200), yticklabels=range(200), cmap="viridis", annot=False, fmt='g', square=True,
        #             vmin=vmin, vmax=vmax)
        # plt.xticks(fontsize=6)  # Adjust the font size here
        # plt.yticks(fontsize=6)
        # plt.xlabel('Predicted', fontsize=12)
        # plt.ylabel('True', fontsize=12)
        # plt.title(f'Confusion Matrix {name}', fontsize=20)
        #
        # # Save the plot as an SVG file
        # svg_path = f"confusion_matrix_{self.config.model_name}_{seed}.png"
        # plt.tight_layout()
        # plt.savefig(svg_path, format="png")
        # plt.close()
        #
        # # Log the confusion matrix image to wandb
        # wandb.log({f"{self.config.model_name}_{name}": wandb.Image(f"confusion_matrix_{self.config.model_name}_{seed}.png",
        #                                            caption=f'Seed: {seed}')})
        # # Log the SVG file as an artifact in WandB
        # artifact = wandb.Artifact(f"confusion_matrix_{name}", type="visualization")
        # artifact.add_file(svg_path)
        # wandb.log_artifact(artifact)

        # # Log the confusion matrix to WandB
        # wandb.log({"confusion_matrix_ViT_Lite": wandb.plot.confusion_matrix(probs=None,
        #                                                            y_true=np.concatenate(all_targets),
        #                                                            preds=np.concatenate(all_preds),
        #                                                            class_names=[str(i) for i in range(200)])})

        # log = {
        #     'top_1': self.test_acc.compute().cpu().numpy(),
        #     'top_3': top_3.compute().cpu().numpy(),
        #     'top_5': top_5.compute().cpu().numpy(),
        # }

        log = {
            'val_acc': self.test_acc.compute()
        }

        self.test_acc.reset()
        top_3.reset()
        top_5.reset()
        # confusion_matrix.reset()

        return log

    def confusion_matrix(self, test_loader=None, name='nunya'):
        """
        Create a confusion matrix

        :return: confusion matrix
        """

        self.model.to('cuda')
        device = next(self.model.parameters()).device
        self.test_acc.to(device)
        self.model.eval()

        # Initialize the confusion matrix metric
        confusion_matrix = MulticlassConfusionMatrix(num_classes=200).to(device)
        mca = MulticlassAccuracy(num_classes=200, average=None).to(device)

        test_loader_wrapped = tqdm(enumerate(test_loader), desc=f'Testing... {name}', total=len(test_loader))

        with torch.no_grad():
            for batch_idx, (data, target) in test_loader_wrapped:
                data, target = data.to(device), target.to(device)

                data = self.normalisation(data)
                output = self.model(data)

                self.test_acc.update(output, target)
                confusion_matrix.update(output, target)
                mca.update(output, target)

                test_loader_wrapped.set_postfix(test_acc=f'{self.test_acc.compute().item():.3f}')

        # Compute the confusion matrix
        cm = confusion_matrix.compute().cpu().numpy()
        mc = mca.compute().cpu().numpy()

        self.test_acc.reset()
        confusion_matrix.reset()
        mca.reset()

        return cm, mc

class SimpleViTModule(pl.LightningModule):

    def __init__(self, config, num_classes, model, optimizer, scheduler,  **kwargs):
        super().__init__()
        self.config = config
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.epoch_count = 0
        self.model = model
        self.train_criterion = torch.nn.CrossEntropyLoss()
        self.val_criterion = torch.nn.CrossEntropyLoss()
        self.num_classes = num_classes

        self.val_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_acc = torchmetrics.Accuracy(task='multiclass', num_classes=num_classes)
        self.test_accs = []

    def training_step(self, batch, batch_idx):

        x, y = batch

        # forward pass
        y_hat = self.model(x)

        # calculate loss
        loss = self.train_criterion(y_hat, y)

        # log loss
        self.log_train_metrics(loss, y_hat, y)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch

        # forward pass
        y_hat = self.model(x)

        # calculate loss
        loss = self.val_criterion(y_hat, y)

        # log loss
        self.log('val_loss', loss, on_epoch=True, on_step=False, logger=True, sync_dist=True, prog_bar=False,
                 rank_zero_only=True)
        self.val_acc(y_hat, y)
        self.log('val_acc', self.val_acc, on_epoch=True, on_step=False, logger=True, prog_bar=True, sync_dist=True,
                 rank_zero_only=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        # forward pass
        y_hat = self.model(x)
        acc = self.test_acc(y_hat, y)

        self.log('test_acc', acc, prog_bar=False, on_epoch=True, on_step=False)
        return {'test_acc': acc}

    def on_test_epoch_end(self):
        final_acc = self.test_acc.compute()
        # Log final aggregated metric
        self.log('final_test_acc', final_acc)
        return final_acc

    def on_validation_end(self):
        print()

    def log_train_metrics(self, loss, y_hat, y):
        self.log(
            f'train_loss', loss,
            on_epoch=True, logger=True, sync_dist=True, rank_zero_only=True
        )
        return loss

    def configure_optimizers(self):
        return {"optimizer": self.optimizer,
                "lr_scheduler": self.scheduler}

   



class NormalJSDModule(BaseModule):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.train_criterion = JSDLoss(lambda_=self.config.lambda_)
        using_augmix = self.config.enable_aug.use_augmix

        if using_augmix:
            print('Using AugMix')
            self.training_step = self.training_step_augmix
        else:
            print('Not using AugMix')
            self.training_step = self.training_step_noaugmix

    def training_step_augmix(self, batch, batch_idx):
        (x1, x2, x3), y = batch
        x2, x3 = self.train_aug(x2), self.train_aug(x3)
        return self.do_rest(x1, x2, x3, y)

    def training_step_noaugmix(self, batch, batch_idx):
        x1, y = batch
        x2, x3 = self.train_aug(x1), self.train_aug(x1)
        return self.do_rest(x1, x2, x3, y)

    def do_rest(self, x1, x2, x3, y):
        # forward pass
        y1 = self.model(self.normalisation(x1))
        y2 = self.model(self.normalisation(x2))
        y3 = self.model(self.normalisation(x3))

        # calculate loss
        loss_clean, loss_cst = self.train_criterion(y1, y2, y3, y)

        # log loss
        self.log_train_metrics(loss_clean, y1, y)
        return loss_clean + loss_cst


class AdvJSDModule(BaseModule):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.train_criterion = JSDLoss(lambda_=self.config.lambda_)
        using_augmix = self.config.enable_aug.use_augmix

        if using_augmix:
            print('Using AugMix')
            self.training_step = self.training_step_augmix
        else:
            print('Not using AugMix')
            self.training_step = self.training_step_noaugmix

    def training_step_augmix(self, batch, batch_idx):
        (x1, x2), y = batch

        y1, y2 = self.model(self.normalisation(x1)), self.model(self.normalisation(self.train_aug(x2)))
        return self.do_rest(x1, y1, y2, y)

    def training_step_noaugmix(self, batch, batch_idx):
        x1, y = batch

        x2 = self.train_aug(x1)

        y1, y2 = self.model(self.normalisation(x1)), self.model(self.normalisation(x2))
        return self.do_rest(x1, y1, y2, y)

    def do_rest(self, x1, y1, y2, y):
        self.model.apply(lambda m: setattr(m, 'route', 'A'))
        y3 = self.model(self.normalisation(self.attack(x1)))
        self.model.apply(lambda m: setattr(m, 'route', 'M'))
        loss_clean, loss_cst = self.train_criterion(y1, y2, y3, y)
        self.log_train_metrics(loss_clean, y1, y)
        return loss_clean + loss_cst


class AdvCombinationJSDModule(BaseModule):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.train_criterion = JSDLoss(lambda_=self.config.lambda_)
        using_augmix = self.config.enable_aug.use_augmix

        if using_augmix:
            print('Using AugMix')
            self.training_step = self.training_step_augmix
        else:
            print('Not using AugMix')
            self.training_step = self.training_step_noaugmix

    def training_step_augmix(self, batch, batch_idx):
        (x1, x2), y = batch
        x2 = self.train_aug(x2)
        return self.do_rest(x1, x2, y)

    def training_step_noaugmix(self, batch, batch_idx):
        x1, y = batch
        x2 = self.train_aug(x1)
        return self.do_rest(x1, x2, y)

    def do_rest(self, x1, x2, y):
        y1 = self.model(self.normalisation(x1))

        self.model.apply(lambda m: setattr(m, 'route', 'A'))
        y2 = self.model(self.normalisation(x2))
        y3 = self.model(self.normalisation(self.attack(x1)))
        self.model.apply(lambda m: setattr(m, 'route', 'M'))

        loss_clean, loss_cst = self.train_criterion(y1, y2, y3, y)
        self.log_train_metrics(loss_clean, y1, y)
        return loss_clean + loss_cst


class AdvModule(BaseModule):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        using_augmix = self.config.enable_aug.use_augmix

        if using_augmix:
            print('Using AugMix')
            if self.config.enable_aug.use_mix:
                print('Using Mixup and Cutmix Step')
                self.training_step = self.mixing_training_step_augmix
            else:
                print('Using Normal Step')
                self.training_step = self.training_step_augmix
        else:
            print('Not using AugMix')
            if self.config.enable_aug.use_mix:
                print('Using Mixup and Cutmix Step')
                self.training_step = self.mixing_training_step
            else:
                print('Using Normal Step')
                self.training_step = self.training_step_noaugmix

    def mixing_training_step(self, batch, batch_idx):
        x, y = batch
        x_aug_mix, y_mix = self.mixer(self.train_aug(x), y)
        x_mix, y_adv = self.mixer(x, y)

        y_pred = self.model(self.normalisation(x_aug_mix))
        self.model.apply(lambda m: setattr(m, 'route', 'A'))
        y_adv_pred = self.model(self.normalisation(self.attack(x_mix)))
        self.model.apply(lambda m: setattr(m, 'route', 'M'))

        loss_clean, loss_adv = self.train_criterion(y_pred, y_mix), self.train_criterion(y_adv_pred, y_adv)
        self.log_train_metrics(loss_clean, y_pred, y_mix)
        return (loss_clean + loss_adv) / 2.

    def mixing_training_step_augmix(self, batch, batch_idx):
        (x1, x2), y = batch
        x_aug_mix, y_mix = self.mixer(self.train_aug(x2), y)
        x_adv_mix, y_adv = self.mixer(x1, y)

        y_pred = self.model(self.normalisation(x_aug_mix))
        self.model.apply(lambda m: setattr(m, 'route', 'A'))
        y_adv_pred = self.model(self.normalisation(self.attack(x_adv_mix)))
        self.model.apply(lambda m: setattr(m, 'route', 'M'))

        loss_clean, loss_adv = self.train_criterion(y_pred, y_mix), self.train_criterion(y_adv_pred, y_adv)
        self.log_train_metrics(loss_clean, y_pred, y_mix)
        return (loss_clean + loss_adv) / 2.

    def training_step_augmix(self, batch, batch_idx):
        (x1, x2), y = batch

        y2 = self.model(self.normalisation(self.train_aug(x2)))
        loss = self.do_rest(x1, y2, y)
        return loss

    def training_step_noaugmix(self, batch, batch_idx):
        x1, y = batch
        y2 = self.model(self.normalisation(self.train_aug(x1)))

        loss = self.do_rest(x1, y2, y)
        return loss

    def do_rest(self, x1, y2, y):
        self.model.apply(lambda m: setattr(m, 'route', 'A'))
        y1 = self.model(self.normalisation(self.attack(x1)))
        self.model.apply(lambda m: setattr(m, 'route', 'M'))
        loss_clean, loss_adv = self.train_criterion(y1, y), self.train_criterion(y2, y)
        self.log_train_metrics(loss_clean, y1, y)
        return (loss_clean + loss_adv) / 2.


def get_module_class(config):
    if config.enable_attack:
        if config.use_jsd:
            if config.orthogonal_combination:
                print('Using AdvJSDModule - Orthogonal')
                return AdvJSDModule
            else:
                print('Using AdvJSDModule - Combination')
                return AdvCombinationJSDModule
        else:
            print('Using AdvModule')
            return AdvModule
    else:
        if config.use_jsd:
            print('Using NormalJSDModule')
            return NormalJSDModule
        else:
            print('Using BaseModule')
            return BaseModule
