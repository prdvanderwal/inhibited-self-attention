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

from project.trainers.utils import init_optims_from_config
from torchmetrics.classification import MulticlassConfusionMatrix, MulticlassAccuracy
import matplotlib.pyplot as plt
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


class BaseModule(pl.LightningModule):

    def __init__(self, config, num_classes, model,  **kwargs):
        super().__init__()
        self.config = config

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

        log = {
            'val_acc': self.test_acc.compute()
        }

        self.test_acc.reset()
        top_3.reset()
        top_5.reset()
        # confusion_matrix.reset()

        return log


def get_module_class(config):
    print('Using BaseModule')
    return BaseModule
