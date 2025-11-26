import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision import transforms as T
import torchvision.transforms.functional as TF
import random

class CityscapesDataset(Dataset):
    """
    Cityscapes dataset for semantic segmentation.
    Expected dataset structure:
    cityscapes/
    ├── gtFine/
    │   ├── train/
    │   ├── val/
    │   └── test/
    │       └── <city>/<city>_<seq>_<frame>_gtFine_labelIds.png
    └── leftImg8bit/
        ├── train/
        ├── val/
        └── test/
            └── <city>/<city>_<seq>_<frame>_leftImg8bit.png
    """
    
    # Mapping from original Cityscapes 35 classes to 19 + 1 (ignore) classes
    # This mapping is standard in many Cityscapes segmentation benchmarks.
    # The 'id' is the original label ID, 'trainId' is the ID used for training.
    # 'ignoreInEval' indicates if the class should be ignored during evaluation.
    # Classes with trainId=255 are ignored.
    ID_TO_TRAINID = {
        -1: 255, 0: 255, 1: 255, 2: 255, 3: 255, 4: 255, 5: 255, 6: 255, 7: 0, # road
        8: 1, # sidewalk
        9: 255, 10: 255, 11: 2, # building
        12: 3, # wall
        13: 4, # fence
        14: 255, 15: 255, 16: 255, 17: 5, # pole
        18: 255, 19: 6, # traffic light
        20: 7, # traffic sign
        21: 8, # vegetation
        22: 9, # terrain
        23: 10, # sky
        24: 11, # person
        25: 12, # rider
        26: 13, # car
        27: 14, # truck
        28: 15, # bus
        29: 255, 30: 255, 31: 16, # train
        32: 17, # motorcycle
        33: 18, # bicycle
    }

    def __init__(self, root, split='train', transform=None):
        self.root = root
        self.split = split
        self.transform = transform
        self.images = []
        self.masks = []
        self.num_classes = 19 # 19 semantic classes
        self.ignore_index = 255 # Standard ignore index for Cityscapes

        self._load_data()

    def _load_data(self):
        img_dir = os.path.join(self.root, 'leftImg8bit', self.split)
        mask_dir = os.path.join(self.root, 'gtFine', self.split)

        for city in os.listdir(img_dir):
            city_img_path = os.path.join(img_dir, city)
            city_mask_path = os.path.join(mask_dir, city)
            for filename in os.listdir(city_img_path):
                if filename.endswith('_leftImg8bit.png'):
                    img_path = os.path.join(city_img_path, filename)
                    # Construct mask filename by replacing '_leftImg8bit.png' with '_gtFine_labelIds.png'
                    mask_filename = filename.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                    mask_path = os.path.join(city_mask_path, mask_filename)

                    if os.path.exists(mask_path):
                        self.images.append(img_path)
                        self.masks.append(mask_path)
                    else:
                        print(f"Warning: Missing mask for image: {img_path}")
        print(f"Found {len(self.images)} images for {self.split} split.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        mask = Image.open(self.masks[idx]) # Cityscapes masks are single channel (L mode) by default

        # Convert original label IDs to train IDs
        mask_np = np.array(mask, dtype=np.uint8)
        mapped_mask = np.full_like(mask_np, self.ignore_index, dtype=np.uint8)
        for k, v in self.ID_TO_TRAINID.items():
            mapped_mask[mask_np == k] = v
        
        mask = Image.fromarray(mapped_mask)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        return image, mask

import torch
import numpy as np
from PIL import Image
import random
import torchvision.transforms.functional as TF
from torchvision import transforms as T


class Compose:
    """
    Composes several transforms together.
    Args:
        transforms (list of ``Transform`` objects): list of transforms to compose.
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        for t in self.transforms:
            img, mask = t(img, mask)
        return img, mask


class RandomResize:
    """
    Randomly resizes an image and mask, similar to MMSegmentation's RandomResize.
    This transform is custom because torchvision's RandomResize does not directly
    support scaling relative to a target size with a ratio range while maintaining
    aspect ratio for both image and mask simultaneously.
    Args:
        scale (tuple): Target size (width, height) for resizing.
        ratio_range (tuple): Range of ratios for random scaling.
        keep_ratio (bool): If True, maintain aspect ratio.
    """

    def __init__(self, scale=(2048, 1024), ratio_range=(0.5, 2.0), keep_ratio=True):
        self.scale = scale
        self.ratio_range = ratio_range
        self.keep_ratio = keep_ratio

    def __call__(self, img, mask):
        target_w, target_h = self.scale

        # Randomly choose a ratio
        ratio = random.uniform(self.ratio_range[0], self.ratio_range[1])

        if self.keep_ratio:
            # Calculate new dimensions while maintaining aspect ratio
            # and scaling relative to the target scale
            new_h = int(target_h * ratio)
            new_w = int(target_w * ratio)

            # Ensure the shorter side is at least 1 pixel
            if new_h == 0: new_h = 1
            if new_w == 0: new_w = 1

            img = img.resize((new_w, new_h), Image.BILINEAR)
            mask = mask.resize((new_w, new_h), Image.NEAREST)
        else:
            # If not keeping ratio, just resize to the scaled target size
            new_h = int(img.size[1] * ratio)
            new_w = int(img.size[0] * ratio)
            img = img.resize((new_w, new_h), Image.BILINEAR)
            mask = mask.resize((new_w, new_h), Image.NEAREST)

        return img, mask


class RandomCrop:
    """
    Randomly crops an image and mask.
    This transform is custom because torchvision's RandomCrop does not directly
    support applying to both image and mask simultaneously, nor does it include
    MMSegmentation's `cat_max_ratio` logic.
    Args:
        crop_size (tuple): Desired output size (height, width) of the crop.
        ignore_index (int): Pixel value to fill padded regions in mask.
    """

    def __init__(self, crop_size=(768, 768), ignore_index=255):
        self.crop_h, self.crop_w = crop_size
        self.ignore_index = ignore_index

    def __call__(self, img, mask):
        w, h = img.size

        # Pad if image is smaller than crop_size
        pad_h = max(0, self.crop_h - h)
        pad_w = max(0, self.crop_w - w)

        if pad_h > 0 or pad_w > 0:
            img = TF.pad(img, (0, 0, pad_w, pad_h), fill=0) # Pad with black for image
            mask = TF.pad(mask, (0, 0, pad_w, pad_h), fill=self.ignore_index) # Pad with ignore_index for mask
            w, h = img.size # Update dimensions after padding

        # Get parameters for random crop
        i, j, h_crop, w_crop = T.RandomCrop.get_params(img, output_size=(self.crop_h, self.crop_w))

        img = TF.crop(img, i, j, h_crop, w_crop)
        mask = TF.crop(mask, i, j, h_crop, w_crop)

        return img, mask


class RandomFlip:
    """
    Randomly flips an image and mask horizontally.
    This transform is a wrapper around torchvision.transforms.functional.hflip
    to apply it consistently to both image and mask.
    Args:
        prob (float): Probability of flipping.
    """

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, img, mask):
        if random.random() < self.prob:
            img = TF.hflip(img)
            mask = TF.hflip(mask)
        return img, mask


class PhotoMetricDistortion:
    """
    Applies photometric distortions to an image using torchvision.transforms.ColorJitter.
    Note: This is a simplified version and may not exactly replicate MMSegmentation's PhotoMetricDistortion
    which has more complex ordering and and conditional application of transforms.
    Args:
        brightness_factor (tuple): Range for random brightness adjustment.
        contrast_factor (tuple): Range for random contrast adjustment.
        saturation_factor (tuple): Range for random saturation adjustment.
        hue_factor (tuple): Range for random hue adjustment.
    """

    def __init__(self, brightness_factor=(0.5, 1.5), contrast_factor=(0.5, 1.5),
                 saturation_factor=(0.5, 1.5), hue_factor=(-0.1, 0.1)):
        self.color_jitter = T.ColorJitter(
            brightness=brightness_factor,
            contrast=contrast_factor,
            saturation=saturation_factor,
            hue=hue_factor
        )

    def __call__(self, img, mask):
        img = self.color_jitter(img)
        return img, mask


class NormalizeAndToTensor:
    """
    Converts image to tensor and normalizes it. Converts mask to long tensor.
    This transform is a wrapper around torchvision.transforms.ToTensor and Normalize
    to apply them within a unified image-mask pipeline.
    Args:
        mean (list): Mean values for each channel.
        std (list): Standard deviation values for each channel.
    """

    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=mean, std=std)

    def __call__(self, img, mask):
        img = self.to_tensor(img)
        img = self.normalize(img)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        return img, mask


class Resize:
    """
    Resizes an image and mask to a fixed size.
    This transform is custom because torchvision's Resize does not directly
    support applying to both image and mask simultaneously while maintaining
    aspect ratio based on a target scale.
    Args:
        scale (tuple): Target size (width, height) for resizing.
        keep_ratio (bool): If True, maintain aspect ratio.
    """

    def __init__(self, scale=(2048, 1024), keep_ratio=True):
        self.scale = scale
        self.keep_ratio = keep_ratio

    def __call__(self, img, mask):
        target_w, target_h = self.scale

        if self.keep_ratio:
            w, h = img.size
            # Calculate ratio based on shorter side to fit within target scale while maintaining aspect ratio
            ratio = min(target_w / w, target_h / h)
            new_w, new_h = int(w * ratio), int(h * ratio)

            img = img.resize((new_w, new_h), Image.BILINEAR)
            mask = mask.resize((new_w, new_h), Image.NEAREST)
        else:
            img = img.resize((target_w, target_h), Image.BILINEAR)
            mask = mask.resize((target_w, target_h), Image.NEAREST)

        return img, mask


class ResizeShortestSide:
    """
    Resizes the image and mask such that the shortest side matches the specified size.
    Maintains aspect ratio.
    """
    def __init__(self, shortest_size, interpolation=Image.BILINEAR):
        self.shortest_size = shortest_size
        self.interpolation = interpolation

    def __call__(self, img, mask):
        w, h = img.size
        if w < h:
            new_w = self.shortest_size
            new_h = int(self.shortest_size * h / w)
        else:
            new_h = self.shortest_size
            new_w = int(self.shortest_size * w / h)
        img = img.resize((new_w, new_h), self.interpolation)
        mask = mask.resize((new_w, new_h), Image.NEAREST)
        return img, mask


class CenterCrop:
    """
    Performs a center crop on the image and mask.
    """
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, img, mask):
        img = TF.center_crop(img, self.size)
        mask = TF.center_crop(mask, self.size)
        return img, mask


# --- MMSegmentation-style Pipelines ---

def get_mmseg_train_pipeline(crop_size=(768, 768)):
    return Compose([
        RandomResize(scale=(2048, 1024), ratio_range=(0.5, 2.0), keep_ratio=True),
        RandomCrop(crop_size=crop_size, ignore_index=255),
        RandomFlip(prob=0.5),
        PhotoMetricDistortion(), # Simplified version using ColorJitter
        NormalizeAndToTensor()
    ])

def get_mmseg_val_pipeline():
    """
    Standard validation pipeline for full-image evaluation (e.g., for final testing).
    Resizes to (2048, 1024) maintaining aspect ratio.
    """
    return Compose([
        Resize(scale=(2048, 1024), keep_ratio=True),
        NormalizeAndToTensor()
    ])

def get_mmseg_train_monitoring_val_pipeline(crop_size=(768, 768)):
    """
    Validation pipeline for monitoring during training.
    Resizes shortest side to min(crop_size) and then center crops to crop_size.
    """
    return Compose([
        ResizeShortestSide(min(crop_size)),
        CenterCrop(crop_size),
        NormalizeAndToTensor()
    ])


from torch.utils.data import Subset

def get_cityscapes_loaders(root, args, num_workers=8, val_subset_size=500):
    train_transform = get_mmseg_train_pipeline(crop_size=(768, 768))
    val_transform = get_mmseg_train_monitoring_val_pipeline(crop_size=(768, 768))
    test_transform = get_mmseg_val_pipeline()


    root = os.path.join(root, 'CityScapes')
    print(f'Root: {root}')

    # Create datasets
    train_dataset = CityscapesDataset(root=root, split='train', transform=train_transform)
    full_val_dataset = CityscapesDataset(root=root, split='val', transform=val_transform)
    test_dataset = CityscapesDataset(root=root, split='val', transform=test_transform)

    # # Randomly split val dataset into 500 val + rest as test
    # indices = list(range(len(full_val_dataset)))
    # random.seed(args.seed)  # for reproducibility
    # random.shuffle(indices)

    # val_indices = indices[:val_subset_size]
    # test_indices = indices[val_subset_size:]

    # val_dataset = Subset(full_val_dataset, val_indices)
    # test_dataset = Subset(full_val_dataset, test_indices)

    # Samplers
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    val_sampler = torch.utils.data.distributed.DistributedSampler(full_val_dataset, shuffle=False)
    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False)

    # Loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        full_val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, train_sampler, val_loader, val_sampler, test_loader, test_sampler


import torch
import torch.nn.functional as F

# def sliding_window_test(model, image, crop_size=768, stride=512, num_classes=19):
#     """
#     Sliding window inference for a single image.
#     image: (1, C, H, W) tensor
#     """
#     model.eval()
#     batch, channels, h, w = image.size()
#     device = image.device

#     final_pred = torch.zeros((batch, num_classes, h, w), device=device)
#     count_mat = torch.zeros((batch, 1, h, w), device=device)

#     with torch.no_grad():
#         # Main sliding window
#         for top in range(0, h - crop_size + 1, stride):
#             for left in range(0, w - crop_size + 1, stride):
#                 crop = image[:, :, top:top+crop_size, left:left+crop_size]
#                 pred = model(crop)
#                 final_pred[:, :, top:top+crop_size, left:left+crop_size] += pred
#                 count_mat[:, :, top:top+crop_size, left:left+crop_size] += 1

#         # Handle bottom edge
#         if h % stride != 0:
#             top = h - crop_size
#             for left in range(0, w - crop_size + 1, stride):
#                 crop = image[:, :, top:top+crop_size, left:left+crop_size]
#                 pred = model(crop)
#                 final_pred[:, :, top:top+crop_size, left:left+crop_size] += pred
#                 count_mat[:, :, top:top+crop_size, left:left+crop_size] += 1

#         # Handle right edge
#         if w % stride != 0:
#             left = w - crop_size
#             for top in range(0, h - crop_size + 1, stride):
#                 crop = image[:, :, top:top+crop_size, left:left+crop_size]
#                 pred = model(crop)
#                 final_pred[:, :, top:top+crop_size, left:left+crop_size] += pred
#                 count_mat[:, :, top:top+crop_size, left:left+crop_size] += 1

#         # Handle bottom-right corner
#         if h % stride != 0 and w % stride != 0:
#             top = h - crop_size
#             left = w - crop_size
#             crop = image[:, :, top:top+crop_size, left:left+crop_size]
#             pred = model(crop)
#             final_pred[:, :, top:top+crop_size, left:left+crop_size] += pred
#             count_mat[:, :, top:top+crop_size, left:left+crop_size] += 1

#     final_pred = final_pred / count_mat.clamp(min=1e-6)
#     return final_pred


def sliding_window_test(model, image, crop_size=768, stride=512, num_classes=19):
    """
    Perform sliding window testing on a single image
    """
    batch, channels, h, w = image.size()
    device = image.device
    
    # Initialize prediction and count tensors
    final_pred = torch.zeros((batch, num_classes, h, w), device=device)
    count_mat = torch.zeros((batch, 1, h, w), device=device)
    
    with torch.no_grad():
        # Slide window across the image
        for top in range(0, h - crop_size + 1, stride):
            for left in range(0, w - crop_size + 1, stride):
                # Crop image
                crop_img = image[:, :, top:top+crop_size, left:left+crop_size]
                
                # Forward pass
                pred = model(crop_img)
                
                # Add to final prediction
                final_pred[:, :, top:top+crop_size, left:left+crop_size] += pred
                count_mat[:, :, top:top+crop_size, left:left+crop_size] += 1
        
        # Handle border regions
        if h - crop_size > 0:
            for left in range(0, w - crop_size + 1, stride):
                # Crop image
                crop_img = image[:, :, h-crop_size:h, left:left+crop_size]
                
                # Forward pass
                pred = model(crop_img)
                
                # Add to final prediction
                final_pred[:, :, h-crop_size:h, left:left+crop_size] += pred
                count_mat[:, :, h-crop_size:h, left:left+crop_size] += 1
        
        if w - crop_size > 0:
            for top in range(0, h - crop_size + 1, stride):
                # Crop image
                crop_img = image[:, :, top:top+crop_size, w-crop_size:w]
                
                # Forward pass
                pred = model(crop_img)
                
                # Add to final prediction
                final_pred[:, :, top:top+crop_size, w-crop_size:w] += pred
                count_mat[:, :, top:top+crop_size, w-crop_size:w] += 1
        
        if h - crop_size > 0 and w - crop_size > 0:
            # Crop image
            crop_img = image[:, :, h-crop_size:h, w-crop_size:w]
            
            # Forward pass
            pred = model(crop_img)
            
            # Add to final prediction
            final_pred[:, :, h-crop_size:h, w-crop_size:w] += pred
            count_mat[:, :, h-crop_size:h, w-crop_size:w] += 1
    
    # Average predictions
    final_pred = final_pred / count_mat
    
    return final_pred