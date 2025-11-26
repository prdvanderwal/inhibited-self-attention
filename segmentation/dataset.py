# ----------------------------------------
# Dataset and transforms
# ----------------------------------------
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


def create_clean_splits(root, val_ratio=0.1, seed=42):
    """
    Create clean train/val splits from trainaug, ensuring no overlap with VOC val
    """
    random.seed(seed)  # For reproducibility
    voc_path = os.path.join(root, 'VOCdevkit', 'VOC2012')
    
    # Get official VOC val set IDs
    val_file = os.path.join(voc_path, 'ImageSets', 'Segmentation', 'val.txt')
    with open(val_file, 'r') as f:
        official_val_ids = set([line.strip() for line in f])
    
    # Get all trainaug IDs
    aug_mask_dir = os.path.join(voc_path, 'SegmentationClassAug')
    all_aug_ids = []
    for filename in os.listdir(aug_mask_dir):
        if filename.endswith('.png'):
            all_aug_ids.append(os.path.splitext(filename)[0])
    
    # Remove any IDs that are in the official val set
    clean_train_ids = [id for id in all_aug_ids if id not in official_val_ids]
    
    # Shuffle and split
    random.shuffle(clean_train_ids)
    split_idx = int(len(clean_train_ids) * (1 - val_ratio))
    
    train_ids = clean_train_ids[:split_idx]
    internal_val_ids = clean_train_ids[split_idx:]
    
    print(f"Clean train set: {len(train_ids)} images")
    print(f"Internal validation set: {len(internal_val_ids)} images")
    print(f"Official validation set: {len(official_val_ids)} images")
    
    return train_ids, internal_val_ids, list(official_val_ids)

class AugmentedVOCSegmentation(Dataset):
    """
    Augmented Pascal VOC 2012 dataset with SBD extension and custom splits
    """
    def __init__(self, root, split='train', transform=None, custom_ids=None):
        """
        Args:
            root: Root directory of VOC dataset (containing VOCdevkit folder)
            split: 'train', 'val', 'trainaug', 'internal_val', or 'official_val'
            transform: Optional transform to be applied
            custom_ids: Optional list of image IDs to use (overrides split)
        """
        self.root = os.path.join(root, 'VOCdevkit', 'VOC2012')
        self.split = split
        self.transform = transform
        self.n_classes = 21  # 20 classes + background
        
        # Get image IDs based on split or custom IDs
        if custom_ids is not None:
            self.image_ids = custom_ids
        elif split == 'trainaug':
            # Use all images that have masks in SegmentationClassAug
            self.image_ids = []
            aug_mask_dir = os.path.join(self.root, 'SegmentationClassAug')
            for filename in os.listdir(aug_mask_dir):
                if filename.endswith('.png'):
                    self.image_ids.append(os.path.splitext(filename)[0])
        else:
            # Use original VOC splits
            split_file = os.path.join(self.root, 'ImageSets', 'Segmentation', 
                                     f'{split}.txt')
            with open(split_file, 'r') as f:
                self.image_ids = [line.strip() for line in f]
        
        print(f"Found {len(self.image_ids)} images in {split} split")
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        
        # Load image
        image_path = os.path.join(self.root, 'JPEGImages', f'{image_id}.jpg')
        image = Image.open(image_path).convert('RGB')
        
        # Load mask (use augmented masks for trainaug and custom splits)
        if self.split in ['trainaug', 'internal_val'] or self.split == 'train' and os.path.exists(os.path.join(self.root, 'SegmentationClassAug', f'{image_id}.png')):
            mask_path = os.path.join(self.root, 'SegmentationClassAug', f'{image_id}.png')
        else:
            mask_path = os.path.join(self.root, 'SegmentationClass', f'{image_id}.png')
        
        mask = Image.open(mask_path)
        
        # Apply transformations
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        else:
            # Default simple transformation
            image = TF.to_tensor(image)
            image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])
            mask = torch.as_tensor(np.array(mask), dtype=torch.long)
            # Convert 255 (ignore) to class index 21 or keep as 255
            mask[mask == 255] = self.n_classes
        
        return image, mask

class VOCSegmentationWithTransform(VOCSegmentation):
    def __init__(self, root, year='2012', image_set='train', transforms=None, download=False):
        super().__init__(root, year=year, image_set=image_set, download=download)
        self.transforms = transforms

    def __getitem__(self, idx):
        image = self.images[idx]
        target = self.masks[idx]

        image = Image.open(image).convert('RGB')
        target = Image.open(target)

        if self.transforms:
            image, target = self.transforms(image, target)

        return image, target

class SETRStyleTransform:
    def __init__(self, crop_size=512, scale_range=(512, 1024), ignore_index=21):
        self.crop_size = crop_size
        self.scale_range = scale_range
        self.ignore_index = ignore_index
        self.color_jitter = T.ColorJitter(0.5, 0.5, 0.5, 0.2)

    def __call__(self, image, mask):
        # Random resize with short side in scale_range
        short_size = random.randint(*self.scale_range)
        w, h = image.size
        if h > w:
            new_w = short_size
            new_h = int(short_size * h / w)
        else:
            new_h = short_size
            new_w = int(short_size * w / h)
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
            image = F.hflip(image)
            mask = F.hflip(mask)

        # Photometric distortion
        image = self.color_jitter(image)

        # To tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])

        # Convert mask and remap ignore index
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 255] = self.ignore_index

        return image, mask

class EnhancedStyleTransform:
    def __init__(self, crop_size=512, scale_factor=(0.5, 2.0), ignore_index=21):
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
        
        # Convert mask and remap ignore index
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 255] = self.ignore_index
        
        return image, mask



class WarmupAugmentedSegTransform:
    def __init__(self, crop_size=512, warmup_steps=2000, ignore_index=21):
        self.crop_size = crop_size
        self.warmup_steps = warmup_steps
        self.ignore_index = ignore_index
        self.current_step = 0  # You must update this during training

        # === Color jitter configurations ===
        self.warmup_jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        self.full_jitter = T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.2)

    def set_step(self, step):
        self.current_step = step

    def __call__(self, image, mask):
        w, h = image.size

        if self.current_step < self.warmup_steps:
            scale = random.uniform(0.8, 1.2)
            jitter = self.warmup_jitter
            apply_blur = False
            apply_rotation = False
        else:
            scale = random.uniform(0.5, 2.0)
            jitter = self.full_jitter
            apply_blur = random.random() < 0.1
            apply_rotation = random.random() > 0.5

        # Resize with aspect ratio
        new_w, new_h = int(w * scale), int(h * scale)
        image = image.resize((new_w, new_h), Image.BILINEAR)
        mask = mask.resize((new_w, new_h), Image.NEAREST)

        # Pad if needed
        pad_h = max(0, self.crop_size - new_h)
        pad_w = max(0, self.crop_size - new_w)
        if pad_h > 0 or pad_w > 0:
            image = TF.pad(image, (0, 0, pad_w, pad_h), fill=0)
            mask = TF.pad(mask, (0, 0, pad_w, pad_h), fill=255)

        # Random crop
        i, j, h_, w_ = T.RandomCrop.get_params(image, output_size=(self.crop_size, self.crop_size))
        image = TF.crop(image, i, j, h_, w_)
        mask = TF.crop(mask, i, j, h_, w_)

        # Horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # Rotation
        if apply_rotation:
            angle = random.uniform(-10, 10)
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)

        # Blur
        if apply_blur:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 2.0)))

        # Jitter
        image = jitter(image)

        # To tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 255] = self.ignore_index

        return image, mask


class ValTransform:
    def __call__(self, image, mask):
        # Resize
        base_size = 520
        crop_size = 512
        image = image.resize((base_size, base_size), Image.BILINEAR)
        mask = mask.resize((base_size, base_size), Image.NEAREST)

        center_crop = T.CenterCrop(crop_size)
        image = center_crop(image)
        mask = center_crop(mask)    

        # To tensor and normalize image only
        image = T.ToTensor()(image)
        image = T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])(image)

        # Mask to tensor
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 255] = 21  # ignore index

        return image, mask


class TestTransform:
    def __call__(self, image, mask):
        # To tensor and normalize image only
        image = T.ToTensor()(image)
        image = T.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])(image)

        # Mask to tensor
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 255] = 21  # ignore index

        return image, mask




def create_clean_splits(root, val_ratio=0.1, seed=None):
    """
    Create clean train/val splits from trainaug, ensuring no overlap with VOC val
    """
    voc_path = os.path.join(root, 'VOCdevkit', 'VOC2012')

    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
    
    # Get official VOC val set IDs
    val_file = os.path.join(voc_path, 'ImageSets', 'Segmentation', 'val.txt')
    with open(val_file, 'r') as f:
        official_val_ids = set([line.strip() for line in f])
    
    # Get all trainaug IDs
    aug_mask_dir = os.path.join(voc_path, 'SegmentationClassAug')
    all_aug_ids = []
    for filename in os.listdir(aug_mask_dir):
        if filename.endswith('.png'):
            all_aug_ids.append(os.path.splitext(filename)[0])
    
    # Remove any IDs that are in the official val set
    clean_train_ids = [id for id in all_aug_ids if id not in official_val_ids]
    
    # Shuffle and split
    random.shuffle(clean_train_ids)
    split_idx = int(len(clean_train_ids) * (1 - val_ratio))
    
    train_ids = clean_train_ids[:split_idx]
    internal_val_ids = clean_train_ids[split_idx:]
    
    print(f"Clean train set: {len(train_ids)} images")
    print(f"Internal validation set: {len(internal_val_ids)} images")
    print(f"Official validation set: {len(official_val_ids)} images")
    
    return train_ids, internal_val_ids, list(official_val_ids)


def create_distributed_dataloaders(root, args, batch_size=16, val_ratio=0.1, num_workers=8):
    # Create clean splits
    train_ids, internal_val_ids, official_val_ids = create_clean_splits(root, val_ratio, seed=args.seed)
    
    # Define transforms
    train_transform = EnhancedStyleTransform(crop_size=512)
    val_transform = ResizeKeepRatioCenterCrop(short_side=520, crop_size=512)  # No augmentation for validation
    test_transform = TestTransform()
    
    # Create datasets
    train_dataset = AugmentedVOCSegmentation(
        root=root,
        transform=train_transform,
        custom_ids=train_ids
    )
    
    # internal_val_dataset = AugmentedVOCSegmentation(
    #     root=root,
    #     transform=val_transform,
    #     custom_ids=internal_val_ids
    # )
    
    val_dataset = AugmentedVOCSegmentation(
        root=root,
        split='val',
        transform=val_transform
    )
    
    test_dataset = AugmentedVOCSegmentation(
        root=root,
        split='val',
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
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        mask[mask == 255] = 21  # ignore index

        return image, mask