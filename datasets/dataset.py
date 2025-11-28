import os
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import PIL
from torchvision.datasets import  ImageFolder
from datasets.utils import register_dataset
import json


@register_dataset(dataset='in')
class ImageNet(ImageFolder):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    num_classes = 1000
    image_size = 224

    train_folder = 'ImageNet/train'
    test_folder = 'ImageNet/val'

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False): 
        if download:
            raise NotImplementedError('ImageNet dataset cannot be downloaded automatically')

        # Initialize ImageFolder without transform
        if train:
            root = os.path.join(root, self.train_folder)
        else:
            root = os.path.join(root, self.test_folder)

       
        super().__init__(root, transform=transform, target_transform=target_transform)


@register_dataset(dataset='in200')
class ImageNet200(ImageFolder):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    num_classes = 200
    image_size = 224

    base_folder = 'ImageNet-200'

    train_folder = 'ImageNet-200/train'
    test_folder = 'ImageNet-200/val'

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False, extract_only=True):
        # extract the dataset if it does not exist yet from the zip file in the root folder
        if download:
            raise NotImplementedError('ImageNet dataset cannot be downloaded automatically')

        # Initialize ImageFolder without transform
        if train:
            root = os.path.join(root, self.train_folder)
        else:
            root = os.path.join(root, self.test_folder)

        super().__init__(root, transform=transform, target_transform=target_transform)


@register_dataset(dataset='inS')
class ImageNetS(ImageFolder):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    num_classes = 1000
    image_size = 224

    segmentation_folder = 'ImageNet-S-919/validation-segmentation'
    validation_folder = 'ImageNet-S-919/validation'

    def __init__(self, root, segmentation=False, transform=None, target_transform=None):
        # extract the dataset if it does not exist yet from the zip file in the root folder

        if segmentation:
            root = os.path.join(root, self.segmentation_folder)
        else:
            root = os.path.join(root, self.validation_folder)

        super().__init__(root, transform, target_transform)


@register_dataset(dataset='in200', is_s=True)
class ImageNet200S(ImageFolder):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    num_classes = 200
    image_size = 224

    train_filename = 'imagenet-train.tar.gz'
    test_filename = 'imagenet-val.tar.gz'
    base_folder = 'IN200-S'

    train_folder = 'train'
    test_folder = 'val'

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False, extract_only=True):
        # extract the dataset if it does not exist yet from the zip file in the root folder
        if download:
            raise NotImplementedError('ImageNet dataset cannot be downloaded automatically')

        if train:
            root = os.path.join(root, self.base_folder, self.train_folder)
        else:
            root = os.path.join(root, self.base_folder, self.test_folder)

        super().__init__(root, transform, target_transform)


@register_dataset(dataset='in200', is_c=True)
class ImageNet200C(ImageFolder):
    mean = ImageNet.mean
    std = ImageNet.std
    num_classes = ImageNet.num_classes
    image_size = ImageNet.image_size

    severities = [1, 2, 3, 4, 5]
    corruptions = [
        'gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise',
        'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur',
        'snow', 'frost', 'fog', 'spatter',
        'brightness', 'contrast', 'saturate',
        'elastic_transform', 'pixelate', 'jpeg_compression'
    ]

    filename = 'ImageNet-200C.tar'
    base_folder = 'ImageNet-200C'

    def __init__(
            self,
            root, extract_only=True,
            severity=1, corruption='gaussian_noise',
            transform=None, target_transform=None
    ):

        assert severity in self.severities
        assert corruption in self.corruptions


        path_to_folder = os.path.join(root, self.base_folder, corruption, str(severity))

        super().__init__(path_to_folder, transform=transform, target_transform=target_transform)


@register_dataset(dataset='in200', is_r=True)
class ImageNet200R(ImageFolder):
    
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    num_classes = 200
    image_size = 224

    base_folder = 'imagenet-r'


    def __init__(self, root, train=False, transform=None, target_transform=None, download=False, extract_only=True):
        # extract the dataset if it does not exist yet from the zip file in the root folder
        if download:
            raise NotImplementedError('ImageNet dataset cannot be downloaded automatically')

        # Initialize ImageFolder without transform
        if train:
            root = os.path.join(root, self.base_folder)
        else:
            root = os.path.join(root, self.base_folder)

        super().__init__(root, transform=transform, target_transform=target_transform)


@register_dataset(dataset='in', is_c=True)
class ImageNetC(ImageFolder):
    mean = ImageNet.mean
    std = ImageNet.std
    num_classes = ImageNet.num_classes
    image_size = ImageNet.image_size

    severities = [1, 2, 3, 4, 5]
    corruptions = [
        'gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise',
        'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur', 'gaussian_blur',
        'snow', 'frost', 'fog', 'spatter',
        'brightness', 'contrast', 'saturate',
        'elastic_transform', 'pixelate', 'jpeg_compression'
    ]

    filename = 'ImageNet-C.tar'
    base_folder = 'ImageNet-C'

    def __init__(
            self,
            root, extract_only=True,
            severity=1, corruption='gaussian_noise',
            transform=None, target_transform=None,
    ):

        assert severity in self.severities
        assert corruption in self.corruptions

        # if extract_only:
        #     if not os.path.exists(os.path.join(root, self.base_folder)):
        #         print('Extracting ImageNet-C')
        #         extract_archive(os.path.join(root, self.filename), root, remove_finished=True)

        path_to_folder = os.path.join(root, self.base_folder, corruption, str(severity))
        # self.valid_files = valid_files if valid_files else self.list_valid_files(root)
        super().__init__(path_to_folder, transform=transform, target_transform=target_transform)



@register_dataset(dataset='in', is_c_bar=True)
class ImageNetCBar(ImageFolder):
    mean = ImageNet.mean
    std = ImageNet.std
    num_classes = ImageNet.num_classes
    image_size = ImageNet.image_size

    severities = [1, 2, 3, 4, 5]
    corruptions = [
        'blue_noise_sample', 'brownish_noise', 'caustic_refraction', 'checkerboard_cutout', 'cocentric_sine_waves',
        'inverse_sparkles', 'perlin_noise', 'plasma_noise', 'single_frequency_greyscale', 'sparkles'
    ]

    filename = 'imagenet-c-bar.tar'
    base_folder = 'cbar_download'

    def __init__(
            self,
            root, severity=1, corruption='blue_noise_sample',
            transform=None, target_transform=None
    ):
        assert severity in self.severities
        assert corruption in self.corruptions

        path_to_folder = os.path.join(root, self.base_folder, corruption, str(severity))
        super().__init__(path_to_folder, transform=transform, target_transform=target_transform)

