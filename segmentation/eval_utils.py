import torch
import torch.distributed as dist
from enum import Enum
import numpy as np
import torch.nn.functional as F
import torchvision.transforms as T


class Summary(Enum):
    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f', summary_type=Summary.AVERAGE):
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        total = torch.tensor([self.sum, self.count], dtype=torch.float32, device=device)
        dist.all_reduce(total, dist.ReduceOp.SUM, async_op=False)
        self.sum, self.count = total.tolist()
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)
    
    def summary(self):
        fmtstr = ''
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {count:.3f}'
        else:
            raise ValueError('invalid summary type %r' % self.summary_type)
        
        return fmtstr.format(**self.__dict__)


class ConfusionMatrixMeter:
    """Tracks mIoU using a confusion matrix"""
    def __init__(self,args, num_classes, device, ignore_index):
        self.num_classes = num_classes
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
        self.ignore_index = ignore_index
        self.args = args

    def update(self, pred, target):
        """Update confusion matrix with predictions and targets"""
        if pred.shape != target.shape:
            pred = torch.argmax(pred, dim=1)

        pred = pred.view(-1)
        target = target.view(-1)
        mask = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        indices = self.num_classes * target[mask] + pred[mask]
        cm = torch.bincount(indices, minlength=self.num_classes ** 2)
        cm = cm.reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += cm

    def all_reduce(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        dist.all_reduce(self.confusion_matrix, op=dist.ReduceOp.SUM)

    def compute_miou(self):
        cm = self.confusion_matrix.float()
        intersection = torch.diag(cm)
        union = cm.sum(1) + cm.sum(0) - intersection
        iou = intersection / union.clamp(min=1e-6)

        # # Exclude background (class 0) and ignore_index (e.g., 21)
        if self.args.dataset_name == 'VOC-SBD' or self.args.dataset_name == 'ImageNetS50':
            valid_classes = [i for i in range(1, self.num_classes) if i != self.ignore_index]
            miou = iou[valid_classes].mean().item()
        else:
            miou = iou.mean().item()

        # miou = iou.mean().item()
        return miou
    
    def compute_classwise_iou(self):
        cm = self.confusion_matrix.float()
        intersection = torch.diag(cm)
        union = cm.sum(1) + cm.sum(0) - intersection
        iou = intersection / union.clamp(min=1e-6)
        return iou  # This is a tensor of length num_classes

    def __str__(self):
        return f"mIoU {self.compute_miou():.3f}"

    def summary(self):
        return f"mIoU {self.compute_miou():.3f}"


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def display_summary(self):
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(' '.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


# def compute_iou(pred, target, num_classes, ignore_index=255):
#     """Compute per-class IoU and mean IoU."""
#     pred = pred.view(-1)
#     target = target.view(-1)

#     mask = target != ignore_index
#     pred = pred[mask]
#     target = target[mask]

#     hist = torch.bincount(
#         target * num_classes + pred,
#         minlength=num_classes**2
#     ).reshape(num_classes, num_classes).float()

#     # IoU per class: TP / (TP + FP + FN)
#     intersection = torch.diag(hist)
#     union = hist.sum(1) + hist.sum(0) - intersection

#     iou_per_class = intersection / union.clamp(min=1e-6)
#     miou = iou_per_class.mean().item()
#     return iou_per_class.cpu().numpy(), miou


def mmseg_style_test(model, image, args, base_size=512, scales=(0.5, 0.75, 1.0, 1.25, 1.5, 1.75), 
                            crop_size=512, stride=341, flip=True, multi_scale_test=False):
        """
        Test following MMSegmentation's approach for Pascal VOC 2012
        """
        model.eval()
        batch, channels, orig_h, orig_w = image.size()
        device = image.device
        
        if args.dataset_name == 'VOC-SBD':
            # Step 1: Resize to uniform size (shorter side = base_size, keep aspect ratio)
            if orig_h < orig_w:
                new_h = base_size
                new_w = int(orig_w * new_h / orig_h)
            else:
                new_w = base_size
                new_h = int(orig_h * new_w / orig_w)
            
            resized_img = F.interpolate(image, size=(new_h, new_w), 
                                    mode='bilinear', align_corners=True)
        elif args.dataset_name == 'CityScapes':
            resized_img = image
            new_h = orig_h
            new_w = orig_w
        
        
        # resized_mask = F.interpolate(mask.unsqueeze(1).float(), size=(new_h, new_w), 
        #                           mode='bilinear', align_corners=True).squeeze(1).long()
        
        
        count = 0
        
        with torch.no_grad():
            if multi_scale_test:
                # Initialize final prediction (in original image size)
                final_pred = torch.zeros((batch, args.num_classes, orig_h, orig_w), device=device)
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
                    pred = sliding_window_test(model, scaled_img, args, crop_size, stride)
                    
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
                        flip_pred = sliding_window_test(model, flipped_img, args, crop_size, stride)
                        
                        # Flip the prediction back
                        flip_pred = torch.flip(flip_pred, dims=[3])
                        
                        # Resize back to original size
                        flip_pred = F.interpolate(flip_pred, size=(orig_h, orig_w), 
                                                mode='bilinear', align_corners=True)
                        
                        # Add to final prediction
                        final_pred += flip_pred
                        count += 1
            else:

                final_pred = torch.zeros((batch, args.num_classes, orig_h, orig_w), device=device)
                # Apply sliding window
                pred = sliding_window_test(model, resized_img, args, crop_size, stride)
                
                # Resize prediction back to original size
                pred = F.interpolate(pred, size=(orig_h, orig_w), 
                                    mode='bilinear', align_corners=True)
                
                # Add to final prediction
                final_pred += pred
                count += 1
                
                # # Initialize final prediction (in original image size)
                # final_pred = torch.zeros((batch, args.num_classes, crop_size, crop_size), device=device)
                # # Step 2: Center crop to 512×512
                # crop = T.CenterCrop((crop_size, crop_size))
                # image_cropped = crop(resized_img)
                # resized_mask= crop(resized_mask)

                # # Step 3: Forward pass
                # pred = model(image_cropped)

                # # No interpolation back up — eval is on cropped 512×512 prediction
                # final_pred += pred
                # count += 1

        
        # Average predictions
        final_pred /= count
        
        return final_pred  #, resized_mask
    
def sliding_window_test(model, image, args, crop_size=512, stride=341):
    """
    Perform sliding window testing on a single image
    """
    batch, channels, h, w = image.size()
    device = image.device
    
    # Initialize prediction and count tensors
    final_pred = torch.zeros((batch, args.num_classes, h, w), device=device)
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

# def validate(val_loader, model, criterion, step, rank, args):
#     num_classes = 21  # for Pascal VOC21
#     miou_meter = ConfusionMatrixMeter(num_classes)
#     losses = AverageMeter('Loss', ':.4e', Summary.NONE)
#     progress = ProgressMeter(
#             len(val_loader),
#             [miou_meter, losses],
#             prefix='Val: ')

#     model.eval()
#     with torch.no_grad():
#         for i, (images, targets) in enumerate(val_loader):
#             images = images.to(device)
#             targets = targets.to(device)
            

#             outputs = model(images)  # B x C x H x W
#             loss = criterion(outputs, targets)
#             preds = torch.argmax(outputs, dim=1)  # B x H x W

#             miou_meter.update(preds, targets)
#             losses.update(loss.item(), img.size(0))

#             if i % 10 == 0:
#                 progress.display(i)

#         if dist.is_initialized():
#             miou_meter.all_reduce()

#         progress.display_summary()
    

#     miou = miou_meter.compute_miou()
#     if args.wandb and rank==0:
#         log_data = {
#             'val/loss': losses.avg,
#             'val/mIoU': miou,
#         }
#         wandb.log(log_data, step=step)
    
#     return miou
