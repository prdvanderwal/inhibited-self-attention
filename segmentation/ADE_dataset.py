import os
import torch
import numpy as np
import random
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode


class ADE20KSceneSegmentation(Dataset):
    """
    ADE20K dataset with scene category structure for semantic segmentation
    """
    def __init__(self, root, split='training', transform=None):
        """
        Args:
            root: Root directory of ADE20K dataset
            split: 'training' or 'validation'
            transform: Optional transform to be applied
        """
        self.root = os.path.join(root, split)
        self.split = split
        self.transform = transform
        self.n_classes = 150  # ADE20K has 150 classes
        
        # Find all image files recursively
        self.images = []
        self.masks = []
        
        # Walk through all subdirectories
        for scene_category in sorted(os.listdir(self.root)):
            scene_path = os.path.join(self.root, scene_category)
            if not os.path.isdir(scene_path):
                continue
                
            for scene_type in sorted(os.listdir(scene_path)):
                scene_type_path = os.path.join(scene_path, scene_type)
                if not os.path.isdir(scene_type_path):
                    continue
                    
                # Find all images and corresponding segmentation masks
                for filename in sorted(os.listdir(scene_type_path)):
                    if filename.endswith('.jpg') and not filename.startswith('.'):
                        img_path = os.path.join(scene_type_path, filename)
                        # Corresponding mask has _seg.png suffix
                        mask_filename = filename.replace('.jpg', '_seg.png')
                        mask_path = os.path.join(scene_type_path, mask_filename)
                        
                        if os.path.exists(mask_path):
                            self.images.append(img_path)
                            self.masks.append(mask_path)
        
        print(f"Found {len(self.images)} images in ADE20K {split} split")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.images[idx]
        image = Image.open(image_path).convert('RGB')
        
        # Load mask
        mask_path = self.masks[idx]
        mask = Image.open(mask_path).convert('L')  

        # Convert to numpy and preprocess
        mask_np = np.array(mask)

        # # Add debugging for the first few samples
        # if idx < 5:  # Only check first 5 samples to avoid too much output
        #     print(f"\nSample {idx} - {os.path.basename(mask_path)}")
        #     print(f"Original mask shape: {mask_np.shape}, dtype: {mask_np.dtype}")
        #     print(f"Original unique values: {np.unique(mask_np)}")
        #     print(f"Min: {mask_np.min()}, Max: {mask_np.max()}")

        mask_np = preprocess_ade20k_mask(mask_np, num_classes=150)


        # # Add post-preprocessing check
        # if idx < 5:
        #     print(f"After preprocessing unique values: {np.unique(mask_np)}")
        #     print(f"Min: {mask_np.min()}, Max: {mask_np.max()}")
            
        #     # Check class distribution
        #     for c in range(0, 150, 30):  # Check some classes
        #         count = (mask_np == c).sum()
        #         if count > 0:
        #             print(f"Class {c}: {count} pixels")
        
        # Convert back to PIL Image for transforms
        mask = Image.fromarray(mask_np.astype(np.uint8))
        
        # Apply transformations
        if self.transform is not None:
            # Your transform should convert both image and mask to tensors
            image, mask = self.transform(image, mask)

            # If your transform doesn't convert mask to tensor, do it here
            if not isinstance(mask, torch.Tensor):
                mask = torch.as_tensor(np.array(mask), dtype=torch.long)

        else:
            print('transform not applied caussing problem')
            # Default transformation
            image = TF.to_tensor(image)
            image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
            mask = torch.as_tensor(mask, dtype=torch.long)
        
        # # Final tensor check
        # if idx < 5:
        #     print(f"Final tensor mask shape: {mask.shape}, dtype: {mask.dtype}")
        #     print(f"Final unique values: {torch.unique(mask).cpu().numpy()}")
            
        #     # Check for invalid values
        #     invalid_mask = (mask >= 150) & (mask != 255)
        #     if invalid_mask.any():
        #         print(f"ERROR: Found {invalid_mask.sum().item()} invalid pixels in final tensor!")
    

        
        return image, mask



class ADE20KSETRStyleTransform:
    def __init__(self, crop_size=512, scale_range=(512, 2048), ignore_index=255):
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
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # Photometric distortion
        image = self.color_jitter(image)

        # To tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])

        # Convert mask
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        
        return image, mask


class ADE20KValTransform:
    def __init__(self, crop_size=512):
        self.crop_size=crop_size


    def __call__(self, image, mask):
        # Resize
        base_size = 520
        image = image.resize((base_size, base_size), Image.BILINEAR)
        mask = mask.resize((base_size, base_size), Image.NEAREST)

        center_crop = T.CenterCrop(self.crop_size)
        image = center_crop(image)
        mask = center_crop(mask)    

        # To tensor and normalize image only
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

        # Mask to tensor
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        
        return image, mask
        
def create_ade20k_train_val_split(root, val_ratio=0.1, seed=42):
    """
    Create train/val splits from ADE20K training set
    """
    random.seed(seed)  # For reproducibility
    
    # Find all image files recursively
    all_images = []
    training_dir = os.path.join(root, 'training')
    
    # Walk through all subdirectories
    for scene_category in sorted(os.listdir(training_dir)):
        scene_path = os.path.join(training_dir, scene_category)
        if not os.path.isdir(scene_path):
            continue
            
        for scene_type in sorted(os.listdir(scene_path)):
            scene_type_path = os.path.join(scene_path, scene_type)
            if not os.path.isdir(scene_type_path):
                continue
                
            # Find all images and corresponding segmentation masks
            for filename in sorted(os.listdir(scene_type_path)):
                if filename.endswith('.jpg') and not filename.startswith('.'):
                    img_path = os.path.join(scene_type_path, filename)
                    # Corresponding mask has _seg.png suffix
                    mask_filename = filename.replace('.jpg', '_seg.png')
                    mask_path = os.path.join(scene_type_path, mask_filename)
                    
                    if os.path.exists(mask_path):
                        all_images.append((img_path, mask_path))
    
    # Shuffle and split
    random.shuffle(all_images)
    split_idx = int(len(all_images) * (1 - val_ratio))
    
    train_pairs = all_images[:split_idx]
    val_pairs = all_images[split_idx:]
    
    train_images = [pair[0] for pair in train_pairs]
    train_masks = [pair[1] for pair in train_pairs]
    
    val_images = [pair[0] for pair in val_pairs]
    val_masks = [pair[1] for pair in val_pairs]
    
    print(f"Training set: {len(train_images)} images")
    print(f"Internal validation set: {len(val_images)} images")
    
    return train_images, train_masks, val_images, val_masks

class ADE20KSplitSegmentation(Dataset):
    """
    ADE20K dataset with custom train/val splits
    """
    def __init__(self, images, masks, transform=None):
        """
        Args:
            images: List of image paths
            masks: List of mask paths
            transform: Optional transform to be applied
        """
        self.images = images
        self.masks = masks
        self.transform = transform
        self.n_classes = 150  # ADE20K has 150 classes
        
        assert len(self.images) == len(self.masks), "Images and masks must have the same length"
        print(f"Dataset contains {len(self.images)} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.images[idx]
        image = Image.open(image_path).convert('RGB')
        
        # Load mask
        mask_path = self.masks[idx]
        mask = Image.open(mask_path).convert('L')  

        # Convert to numpy and preprocess
        mask_np = np.array(mask)

        # # Add debugging for the first few samples
        # if idx < 5:  # Only check first 5 samples to avoid too much output
        #     print(f"\nSample {idx} - {os.path.basename(mask_path)}")
        #     print(f"Original mask shape: {mask_np.shape}, dtype: {mask_np.dtype}")
        #     print(f"Original unique values: {np.unique(mask_np)}")
        #     print(f"Min: {mask_np.min()}, Max: {mask_np.max()}")
            
        mask_np = preprocess_ade20k_mask(mask_np, num_classes=150)

        # # Add post-preprocessing check
        # if idx < 5:
        #     print(f"After preprocessing unique values: {np.unique(mask_np)}")
        #     print(f"Min: {mask_np.min()}, Max: {mask_np.max()}")
            
        #     # Check class distribution
        #     for c in range(0, 150, 30):  # Check some classes
        #         count = (mask_np == c).sum()
        #         if count > 0:
        #             print(f"Class {c}: {count} pixels")
        
        # Convert back to PIL Image for transforms
        mask = Image.fromarray(mask_np.astype(np.uint8))
        
        # Apply transformations
        if self.transform is not None:
            # Your transform should convert both image and mask to tensors
            image, mask = self.transform(image, mask)

            # Convert image if still PIL
            if not isinstance(image, torch.Tensor):
                image = TF.to_tensor(image)
                image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
            # Convert mask if still PIL
            if not isinstance(mask, torch.Tensor):
                mask = torch.as_tensor(np.array(mask), dtype=torch.long)


        else:
            print('Transform is None and causing the issue')
            # Default transformation
            image = TF.to_tensor(image)
            image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
            mask = torch.as_tensor(mask, dtype=torch.long)


        # assert image.shape == (3, 512, 512), f"Bad image at idx {idx}, got {image.shape}"
        # assert mask.shape == (512, 512), f"Bad mask at idx {idx}, got {mask.shape}"
        
        # # Final tensor check
        # if idx < 5:
        #     print(f"Final tensor mask shape: {mask.shape}, dtype: {mask.dtype}")
        #     print(f"Final unique values: {torch.unique(mask).cpu().numpy()}")
            
        #     # Check for invalid values
        #     invalid_mask = (mask >= 150) & (mask != 255)
        #     if invalid_mask.any():
        #         print(f"ERROR: Found {invalid_mask.sum().item()} invalid pixels in final tensor!")

        return image, mask

from torch.utils.data import Subset

def create_ade20k_split_dataloaders(root, args, val_ratio=0.1, batch_size=16, num_workers=8):
    # Create train/val splits
    train_images, train_masks, internal_val_images, internal_val_masks = create_ade20k_train_val_split(
        root, val_ratio=val_ratio, seed=args.seed
    )
    
    # Define transforms
    train_transform = ADE20KSETRStyleTransform(crop_size=args.crop_size, scale_range=(args.crop_size,args.crop_size * 4))
    val_transform = ADE20KValTransform(crop_size=args.crop_size)
    
    # # Create datasets
    # train_dataset = ADE20KSplitSegmentation(
    #     images=train_images,
    #     masks=train_masks,
    #     transform=train_transform
    # )
    
    # internal_val_dataset = ADE20KSplitSegmentation(
    #     images=internal_val_images,
    #     masks=internal_val_masks,
    #     transform=val_transform
    # )

    # For official validation set, use the original structure
    train_dataset = ADE20KSceneSegmentation(
        root=root,
        split='training',
        transform=val_transform
    )
        

    # For official validation set, use the original structure
    official_val_dataset = ADE20KSceneSegmentation(
        root=root,
        split='validation',
        transform=val_transform
    )
    
    num_samples = 10
    subset_indices = list(range(num_samples))  # Take first 10 samples
    train_subset = Subset(train_dataset, subset_indices)

    # Create distributed samplers
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_subset)
    # internal_val_sampler = torch.utils.data.distributed.DistributedSampler(internal_val_dataset)
    official_val_sampler = torch.utils.data.distributed.DistributedSampler(official_val_dataset)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    # internal_val_loader = DataLoader(
    #     internal_val_dataset,
    #     batch_size=args.batch_size,
    #     sampler=internal_val_sampler,
    #     shuffle=False,
    #     num_workers=num_workers,
    #     pin_memory=True
    # )
    
    official_val_loader = DataLoader(
        official_val_dataset,
        batch_size=args.batch_size,
        sampler=official_val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, train_sampler, official_val_loader, official_val_sampler


def preprocess_ade20k_mask(mask_np, num_classes=150):
    """
    Preprocess ADE20K mask to ensure valid class indices
    
    Args:
        mask_np: Numpy array of mask
        num_classes: Number of classes (default 150 for ADE20K)
    
    Returns:
        Processed mask with valid class indices
    # """
    # If mask is RGB, take only one channel
    if len(mask_np.shape) == 3:
        mask_np = mask_np[:, :, 0]  # Take first channel
        print('we took the first channel')
    
    # In ADE20K, values should be in range [0, 149]
    # Any value >= 150 should be mapped to ignore_index (255)
    invalid_mask = (mask_np >= num_classes)
    if invalid_mask.any():
        mask_np[invalid_mask] = 255  # Set to ignore index
    
    return mask_np

def voc_mmseg_style_test(model, image, base_size=512, scales=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75), 
                            crop_size=512, stride=341, flip=True):
    """
    Test following MMSegmentation's approach for Pascal VOC 2012
    """
    model.eval()
    batch, channels, orig_h, orig_w = image.size()
    device = image.device
    
    # Step 1: Resize to uniform size (shorter side = base_size, keep aspect ratio)
    if orig_h < orig_w:
        new_h = base_size
        new_w = int(orig_w * new_h / orig_h)
    else:
        new_w = base_size
        new_h = int(orig_h * new_w / orig_w)
    
    resized_img = F.interpolate(image, size=(new_h, new_w), 
                                mode='bilinear', align_corners=True)
    
    # Initialize final prediction (in original image size)
    final_pred = torch.zeros((batch, num_classes, orig_h, orig_w), device=device)
    count = 0
    
    with torch.no_grad():
        for scale in scales:
            # Apply scale
            scaled_h, scaled_w = int(new_h * scale), int(new_w * scale)
            scaled_img = F.interpolate(resized_img, size=(scaled_h, scaled_w), 
                                        mode='bilinear', align_corners=True)
            
            # Apply sliding window at this scale
            # If image is smaller than crop_size, resize to crop_size
            if scaled_h < crop_size or scaled_w < crop_size:
                if scaled_h < scaled_w:
                    resize_h = crop_size
                    resize_w = int(scaled_w * resize_h / scaled_h)
                else:
                    resize_w = crop_size
                    resize_h = int(scaled_h * resize_w / scaled_w)
                scaled_img = F.interpolate(scaled_img, size=(resize_h, resize_w),
                                            mode='bilinear', align_corners=True)
            
            # Apply sliding window
            pred = sliding_window_test(model, scaled_img, crop_size, stride)
            
            # Resize prediction back to original size
            pred = F.interpolate(pred, size=(orig_h, orig_w), 
                                mode='bilinear', align_corners=True)
            
            # Add to final prediction
            final_pred += pred
            count += 1
            
            # Flip augmentation
            if flip:
                # Flip input
                flipped_img = torch.flip(scaled_img, dims=[3])
                
                # Apply sliding window on flipped image
                flip_pred = sliding_window_test(model, flipped_img, crop_size, stride)
                
                # Flip the prediction back
                flip_pred = torch.flip(flip_pred, dims=[3])
                
                # Resize back to original size
                flip_pred = F.interpolate(flip_pred, size=(orig_h, orig_w), 
                                            mode='bilinear', align_corners=True)
                
                # Add to final prediction
                final_pred += flip_pred
                count += 1
    
    # Average predictions
    final_pred /= count
    
    return final_pred

def sliding_window_test(model, image, crop_size=512, stride=341):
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