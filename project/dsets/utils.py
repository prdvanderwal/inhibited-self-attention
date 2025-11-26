from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

_DATASET = {}

_C_DATASET = {}

_C_BAR_DATASET = {}

_P_DATASET = {}

_R_DATASET = {}

_S_DATASET = {}


def register_dataset(cls=None, *, dataset=None, is_c=False, is_c_bar=False, is_p=False, is_r=False, is_s=False):
    """
    A decorator for registering model classes.
    """

    def _register(dataset_class):
        if (not is_c) and (not is_c_bar) and (not is_p) and (not is_r):
            if dataset not in _DATASET:
                _DATASET[dataset] = dataset_class
            return dataset_class
        elif is_c:
            if dataset not in _C_DATASET:
                _C_DATASET[dataset] = dataset_class
            return dataset_class
        elif is_c_bar:
            if dataset not in _C_BAR_DATASET:
                _C_BAR_DATASET[dataset] = dataset_class
            return dataset_class
        elif is_p:
            if dataset not in _P_DATASET:
                _P_DATASET[dataset] = dataset_class
            return dataset_class
        elif is_r:
            if dataset not in _R_DATASET:
                _R_DATASET[dataset] = dataset_class
            return dataset_class
        elif is_s:
            if dataset not in _S_DATASET:
                _S_DATASET[dataset] = dataset_class
            return dataset_class


    if cls is None:
        return _register
    else:
        return _register(cls)


def get_dataset(dataset):
    return _DATASET[dataset]


def get_c_dataset(dataset):
    return _C_DATASET[dataset]

def get_c_bar_dataset(dataset):
    return _C_BAR_DATASET[dataset]

def get_r_dataset(dataset):
    return _R_DATASET[dataset]

def get_s_dataset(dataset):
    return _S_DATASET[dataset]


def get_sun_dataset(config, full_dataset, train_transform, test_transform):
    # Extract the labels for stratification
    labels = [label for label in full_dataset.dataset._labels]

    print('split train and test set')
    # Use StratifiedShuffleSplit to create train, val, test splits
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.9, random_state=config.seed)
    train_idx, temp_idx = next(splitter.split(torch.zeros(len(labels)), labels))

    print('split val and test')
    # Further split the temp set into validation and test
    temp_labels = [labels[i] for i in temp_idx]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.9, random_state=config.seed)
    val_idx, test_idx = next(splitter.split(torch.zeros(len(temp_labels)), temp_labels))

    # Map the temporary indices back to the original indices
    val_idx = [temp_idx[i] for i in val_idx]
    test_idx = [temp_idx[i] for i in test_idx]

    # Create the subsets
    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)
    test_dataset = Subset(full_dataset, test_idx)

    # Apply the transforms to each subset
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = test_transform
    test_dataset.dataset.transform = test_transform

    return train_dataset, val_dataset, test_dataset
