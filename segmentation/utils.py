from torchvision import transforms as T
from torch.utils.data import Dataset, Subset
import torch
import random

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint

# from project.augs import GeneralFourierOnline, GeneralizedPRIMEModule, PRIMEAugModule, AugMixDataset
# from project.augs.apr import APR
# from project.augs.prime import make_original_prime_aug_config

import numpy as np

try:
    import wandb
    from wandb.sdk.lib import RunDisabled
    from wandb.wandb_run import Run
except ModuleNotFoundError:
    # needed for test mocks, these tests shall be updated
    wandb, Run, RunDisabled = None, None, None


class MyWandBLogger(WandbLogger):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def after_save_checkpoint(self, checkpoint_callback: ModelCheckpoint) -> None:
        if self._log_model:
            if checkpoint_callback.best_model_path:
                # get the best model path
                best_model_path = checkpoint_callback.best_model_path
                # log the best model
                wandb.save(best_model_path, base_path=wandb.run.dir)


def weight_decay_param(n, p):
    return (p.ndim >= 2 and n.endswith('weight')) or n.endswith('inhibition_strength') or n.endswith('inhibition_strength_local') or n.endswith('inhibition_strength_global') or n.endswith('locality_scalar')

def get_param_groups(model, weight_decay, lr, lr_backbone_scale=0.1):
    wd_params_backbone = []
    non_wd_params_backbone = []
    wd_params_head = []
    non_wd_params_head = []
    wd_inhi_strength_backbone = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        apply_wd = weight_decay_param(n, p)
        if 'backbone' in n:
            if 'inhibition_strength' in n:
                wd_inhi_strength_backbone.append(p)
            elif apply_wd:
                wd_params_backbone.append(p)
            else:
                non_wd_params_backbone.append(p)
        elif 'seg_head' in n:
            if apply_wd:
                wd_params_head.append(p)
            else:
                non_wd_params_head.append(p)
        else:
            # If some params don't belong clearly to backbone or head, treat as head or handle separately
            if apply_wd:
                wd_params_head.append(p)
            else:
                non_wd_params_head.append(p)

    return [
        {"params": wd_params_backbone, "weight_decay": weight_decay, "lr": lr * lr_backbone_scale},
        {"params": non_wd_params_backbone, "weight_decay": 0., "lr": lr * lr_backbone_scale},
        {"params": wd_params_head, "weight_decay": weight_decay, "lr": lr},
        {"params": non_wd_params_head, "weight_decay": 0., "lr": lr},
        {"params": wd_inhi_strength_backbone, "weight_decay": weight_decay, "lr": lr * lr_backbone_scale}
    ]

# if args.decoupled_weight_decay:
#     args.weight_decay /= args.lr

# param_groups = get_param_groups(ddp_model, args.weight_decay, args.lr, lr_backbone_scale=0.1)

# criterion = nn.CrossEntropyLoss().to(local_rank)

# optimizer = torch.optim.AdamW(param_groups)


class SurroundWithImages:
    def __init__(self, dataset, img_sz=32, border=0):
        self.dataset = dataset
        self.img_sz = img_sz
        self.border = border

    def get_random_images(self, num_samples=8):
        return [random.choice(self.dataset)[0] for _ in range(num_samples)]

    def create_composite_image(self, I, selected_images, border):
        C, N, _ = I.size()

        # Perform the crop by slicing
        I_cropped = I[:, border:self.img_sz-border, border:self.img_sz-border]

        # Update N and M after cropping
        _, N, _ = I_cropped.size()

        # Create an empty canvas of size 3N x 3N with 3 channels
        composite_image = torch.zeros((C, 3 * N, 3 * N), device=I.device)

        # Place the central image I in the middle of the canvas
        composite_image[:, N:2*N, N:2*N] = I_cropped

        # Define the positions to place the 8 images
        positions = [
            (0, 0), (0, N), (0, 2*N),
            (N, 0),         (N, 2*N),
            (2*N, 0), (2*N, N), (2*N, 2*N)
        ]

        # Place the 8 selected images around the central image
        for pos, img in zip(positions, selected_images):
            img = img[:, border:self.img_sz-border, border:self.img_sz-border]
            composite_image[:, pos[0]:pos[0]+N, pos[1]:pos[1]+N] = img

        # Calculate the start and end indices for the crop
        start = (3*N - self.img_sz) // 2
        end = start + self.img_sz

        center_crop = composite_image[:, start:end, start:end]

        return center_crop

    def __call__(self, I):
        B, C, H, W = I.size()
        processed_images = []
        for i in range(B):
            selected_images = self.get_random_images()
            composite_image = self.create_composite_image(I[i], selected_images, self.border)
            processed_images.append(composite_image)
        return torch.stack(processed_images)


class SurroundTransform:
    def __init__(self, dataset, img_sz=32, border=0):
        self.surround_with_images = SurroundWithImages(dataset, img_sz, border)

    def __call__(self, img):
        # Apply the SurroundWithImages transformation
        return self.surround_with_images(img)


def get_standard_transforms(dataset, img_sz, premix='none'):
    if dataset in ['c10', 'c100', 'tin', 'tin10']:
        train_transform = [
            # T.RandomCrop(img_sz, padding=4),
            T.RandomHorizontalFlip(),
        ]

        if premix == 'ta':
            train_transform.append(T.TrivialAugmentWide())
        

       
        train_transform.append(T.ToTensor())

        train_transform = T.Compose(train_transform)

        test_transform = T.Compose([
            T.ToTensor(),
        ])
    elif dataset in ['in', 'in100', 'in200', 'sun397']:
        train_transform = [
            T.RandomResizedCrop(img_sz, antialias=True), T.RandomHorizontalFlip(),
        ]

        if premix == 'ta':
            train_transform.append(T.TrivialAugmentWide())

        train_transform.append(T.ToTensor())

        train_transform = T.Compose(train_transform)

        test_transform = T.Compose([
            T.Resize(256, antialias=True), T.CenterCrop(img_sz),
            T.ToTensor(),
        ])
    else:
        raise NotImplementedError
    return test_transform, train_transform


# def build_augmentations(training_dataset, config, image_size, train_transform):
#     augmentations = []

#     if config.enable_aug.use_prime:
#         aug_config = make_original_prime_aug_config(config.dataset)

#         if config.in_mix:
#             if config.enable_aug.general_fourier:
#                 _gen_fourier_aug = gen_afa_from_config(config, image_size)
#                 aug_config.append(_gen_fourier_aug)

#         prime_module = GeneralizedPRIMEModule(
#             mixture_width=3,
#             mixture_depth=-1,
#             max_depth=3,
#             aug_module=PRIMEAugModule(aug_config),
#         )

#         augmentations.append(prime_module)

#     elif config.enable_aug.use_augmix:

#         def make_augmix_op(order):
#             def augmax_op(image, *args, **kwargs):
#                 return order(image)

#             return augmax_op

#         pipeline = lambda aug: T.Compose([
#             T.PILToTensor(), aug, T.ToPILImage(),
#         ])

#         extra_ops = []
#         if config.enable_aug.general_fourier and config.in_mix:
#             extra_ops.append(
#                 make_augmix_op(
#                     pipeline(
#                         gen_afa_from_config(config, image_size)
#                     )
#                 )
#             )

#         if config.enable_aug.use_augmix:
#             dataset_wrapper = AugMixDataset
#         else:
#             raise NotImplementedError

#         training_dataset = dataset_wrapper(
#             training_dataset,
#             all_ops=True,
#             extra_ops=extra_ops,
#             preprocess=train_transform,
#             aug_severity=3,
#             max_depth=3,
#             mixture_width=3,
#             mixture_depth=-1,
#             no_jsd=not config.use_jsd,
#             retain_clean=config.enable_attack,
#             img_sz=image_size,
#         )
#         augmentations = []

#     if config.enable_aug.use_apr:
#         augmentations.append(
#             APR(p=0.6)
#         )

#     if not config.in_mix:
#         if config.enable_aug.general_fourier:
#             augmentations.append(
#                 gen_afa_from_config(config, image_size)
#             )
    
#     # if image_surround:
#     #     # Create the SurroundTransform instance
#     #     surround_transform = SurroundTransform(training_dataset, img_sz=image_size, border=image_surround)

#     #     # Add the custom SurroundWithImages transformation
#     #     augmentations.append(surround_transform)
    
#     # print(f'Augmentations: {augmentations}')

#     return training_dataset, T.Compose(augmentations), None


def get_best_ckpt(run_id):
    if run_id is not None:
        ckpt_path = wandb.restore('last.ckpt', root=wandb.run.dir, replace=True).name
    else:
        ckpt_path = None
    return ckpt_path


def filter_dataset(dataset: Dataset, samples_per_class: int) -> Subset:
    """
    Filters the given dataset to contain only a specified number of samples per class.

    Args:
        dataset (Dataset): The dataset to filter.
        samples_per_class (int): The number of samples to keep per class.

    Returns:
        Subset: A subset of the original dataset with the specified number of samples per class.
    """
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))
    indices = []

    for class_idx in range(num_classes):
        class_indices = np.where(targets == class_idx)[0]
        selected_indices = np.random.choice(class_indices, samples_per_class, replace=False)
        indices.extend(selected_indices)

    return Subset(dataset, indices)
