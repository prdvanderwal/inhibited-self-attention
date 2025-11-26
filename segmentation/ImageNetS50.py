# import os
# from PIL import Image
# import torch
# from torch.utils.data import Dataset
# import torchvision.transforms.functional as TF
# import numpy as np

import torchvision.transforms.functional as TF
import torchvision.transforms as T
import random
import numpy as np
import torch
from PIL import Image
from torchvision.datasets import VOCSegmentation
import os
import torch
import numpy as np
import random
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import InterpolationMode


def rgb2label_mask(mask_rgb: np.ndarray) -> np.ndarray:
    # 1. Calculate the raw ID using the dataset's formula (R + G * 256)
    raw_class_id_map = mask_rgb[:, :, 0].astype(np.int32) + mask_rgb[:, :, 1].astype(np.int32) * 256

    # 2. Initialize the final mask
    final_class_id_map = raw_class_id_map.copy()

    # 3. Remap the documented ignore value (1000) to 255
    final_class_id_map[raw_class_id_map == 1000] = 255

    # 4. Remap any other values that are NOT 0-49 AND NOT the original 1000 to 255
    invalid_range_mask = (raw_class_id_map < 0) | (raw_class_id_map >= 50)
    final_class_id_map[invalid_range_mask & (raw_class_id_map != 1000)] = 255

    return final_class_id_map.astype(np.int64)

class ImageNetS50Segmentation(Dataset):
    """
    ImageNet-S (subset of 50 classes) segmentation dataset loader
    """

    def __init__(self, root, split='train-semi', transform=None):
        """
        Args:
            root (str): Path to ImageNetS50 directory.
            split (str): 'train-semi' or 'val'.
            transform (callable, optional): A function/transform to apply to image and mask.
        """
        self.root = root
        self.split = split
        self.transform = transform
        self.n_classes = 50  # Adjust if needed

        self.image_dir = os.path.join(root, split)
        self.mask_dir = os.path.join(root, f"{split}-segmentation")

        self.image_paths = []
        self.mask_paths = []

        # Loop over all class folders
        for class_name in sorted(os.listdir(self.image_dir)):
            class_img_dir = os.path.join(self.image_dir, class_name)
            class_mask_dir = os.path.join(self.mask_dir, class_name)

            if not os.path.isdir(class_img_dir):
                continue

            for fname in os.listdir(class_img_dir):
                if fname.endswith(('.jpg', '.jpeg', '.png', '.JPEG')):
                    img_path = os.path.join(class_img_dir, fname)
                    mask_path = os.path.join(class_mask_dir, os.path.splitext(fname)[0] + '.png')

                    if os.path.exists(mask_path):
                        self.image_paths.append(img_path)
                        self.mask_paths.append(mask_path)

        print(f"Loaded {len(self.image_paths)} {split} samples from ImageNet-S50")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        #mask = Image.open(self.mask_paths[idx])  # Assumed to be in PNG format with class labels

        mask = Image.open(self.mask_paths[idx])
        # mask = torch.as_tensor(class_mask, dtype=torch.long)


        if self.transform is not None:
            image, mask = self.transform(image, mask)
        else:
            image = TF.to_tensor(image)
            image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])
            mask = torch.as_tensor(np.array(mask), dtype=torch.long)
            mask[mask == 255] = self.n_classes  # Optional: handle ignore index

        return image, mask



class EnhancedStyleTransform:
    def __init__(self, crop_size=512, scale_factor=(0.5, 2.0), ignore_index=255):
        self.crop_size = crop_size
        self.scale_factor = scale_factor
        self.ignore_index = ignore_index
        self.color_jitter = T.ColorJitter(brightness=0.5, contrast=0.5, 
                                         saturation=0.5, hue=0.2)
        
    def __call__(self, image, mask):
        # Original size
        w, h = image.size
        
        # Random scale (0.5 to 2.0 of original size)
        scale = random.uniform(*self.scale_factor)
        new_w, new_h = int(w * scale), int(h * scale)
        image = image.resize((new_w, new_h), Image.BILINEAR)
        mask = mask.resize((new_w, new_h), Image.NEAREST)
        
        # Padding if needed
        pad_h = max(0, self.crop_size - new_h)
        pad_w = max(0, self.crop_size - new_w)
        if pad_h > 0 or pad_w > 0:
            image = TF.pad(image, (0, 0, pad_w, pad_h), fill=0)
            mask = TF.pad(mask, (0, 0, pad_w, pad_h), fill=255)
        
        # Random crop
        i, j, h, w = T.RandomCrop.get_params(image, output_size=(self.crop_size, self.crop_size))
        image = TF.crop(image, i, j, h, w)
        mask = TF.crop(mask, i, j, h, w)
        
        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
            
        # Random rotation (±10 degrees)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        
        # Random Gaussian blur
        if random.random() < 0.1:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 2.0)))
        
        # Photometric distortion
        image = self.color_jitter(image)
        
        # To tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])
        
        # # Convert mask and remap ignore index
        # mask_np = np.array(mask)
        # mask = rgb2label_mask(mask_np)
        # mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        # mask[mask == 1000] = self.ignore_index

        # max_id = mask.max()
        # min_id = mask.min()
        # if max_id >= 50 or min_id < 0:
        #     print(f"Invalid label value: min={min_id}, max={max_id}")

        # # print(image.shape)
        # # print(mask.shape)
        
        # return image, mask
        mask_np = np.array(mask)
        mask = rgb2label_mask(mask_np)  # Your function
        mask = torch.as_tensor(mask, dtype=torch.long)

        # --- Final Sanity Check (Optional but Recommended) ---
        unique_labels = torch.unique(mask)
        if torch.any(unique_labels > 255):
            print(f"!!! WARNING: Labels > 255 detected: {unique_labels.tolist()}")
        # ---

        return image, mask


class TestTransform:
    def __call__(self, image, mask):
        # To tensor and normalize image only
        image = T.ToTensor()(image)
        image = T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])(image)

        # Mask to tensor
        mask_np = np.array(mask)
        mask = rgb2label_mask(mask_np)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 1000] = 255  # ignore index

        return image, mask

def get_imagenets_loaders(root, args, batch_size=16, val_ratio=0.1, num_workers=8):

    
    # Define transforms
    train_transform = EnhancedStyleTransform(crop_size=512)
    val_transform = ResizeKeepRatioCenterCrop(short_side=512, crop_size=512)  # No augmentation for validation
    test_transform = TestTransform()
    
    # Create datasets
    train_dataset = ImageNetS50Segmentation(
        root=root,
        transform=train_transform
    )
    
    # internal_val_dataset = AugmentedVOCSegmentation(
    #     root=root,
    #     transform=val_transform,
    #     custom_ids=internal_val_ids
    # )
    
    val_dataset = ImageNetS50Segmentation(
        root=root,
        split='validation',
        transform=val_transform
    )
    
    test_dataset = ImageNetS50Segmentation(
        root=root,
        split='validation',
        transform=test_transform
    )
    
    # Create distributed sampler for training
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset)
    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,  # Per-GPU batch size
        sampler=train_sampler,  # Use distributed sampler instead of shuffle
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    # For validation, we can use regular DataLoader since we typically evaluate on a single GPU
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        sampler=test_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, train_sampler, val_loader, val_sampler, test_loader, test_sampler


class ResizeKeepRatioCenterCrop:
    def __init__(self, short_side=520, crop_size=512):
        self.short_side = short_side
        self.crop_size = crop_size
        self.center_crop = T.CenterCrop(crop_size)

    def __call__(self, image, mask):
        # Resize with aspect ratio preserved
        w, h = image.size
        if h < w:
            new_h = self.short_side
            new_w = int(w * new_h / h)
        else:
            new_w = self.short_side
            new_h = int(h * new_w / w)

        image = image.resize((new_w, new_h), Image.BILINEAR)
        mask = mask.resize((new_w, new_h), Image.NEAREST)

        # Center crop to fixed size
        image = self.center_crop(image)
        mask = self.center_crop(mask)

        # Convert image to tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])

        # Convert mask to tensor (long, no normalization)
        mask_np = np.array(mask)
        mask = rgb2label_mask(mask_np)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)

        return image, mask