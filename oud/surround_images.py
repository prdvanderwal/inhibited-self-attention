import os
import random
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import argparse
import tarfile
import os

from project.dsets import get_dataset

class SurroundWithImages:
    def __init__(self, dataset, img_sz=32, border=0):
        self.dataset = dataset
        self.img_sz = img_sz
        self.border = border

    def get_random_images(self, num_samples=8):
        return [random.choice(self.dataset)[0] for _ in range(num_samples)]

    def create_composite_image(self, I, selected_images, border):
        C, N, _ = I.size()

        I_cropped = I[:, border:self.img_sz-border, border:self.img_sz-border]

        _, N, _ = I_cropped.size()

        composite_image = torch.zeros((C, 3 * N, 3 * N), device=I.device)

        composite_image[:, N:2*N, N:2*N] = I_cropped

        positions = [
            (0, 0), (0, N), (0, 2*N),
            (N, 0),         (N, 2*N),
            (2*N, 0), (2*N, N), (2*N, 2*N)
        ]

        for pos, img in zip(positions, selected_images):
            img = img[:, border:self.img_sz-border, border:self.img_sz-border]
            composite_image[:, pos[0]:pos[0]+N, pos[1]:pos[1]+N] = img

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
        return self.surround_with_images(img)


def build_index_to_path_mapping(dataset):
    """Create a mapping from index to image path."""
    index_to_path = {i: dataset.samples[i][0] for i in range(len(dataset))}
    return index_to_path

# def process_and_save_images(dataset, output_dir, transform, batch_size=16, num_workers=4):
#     index_to_path = build_index_to_path_mapping(dataset)

#     def custom_collate_fn(batch):
#         imgs, indices = zip(*batch)
#         imgs = torch.stack(imgs)
#         return imgs, indices

#     data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=custom_collate_fn)

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
#     for batch in data_loader:
#         imgs, img_indices = batch
#         imgs = imgs.to(device)

#         # Apply the transformation
#         transformed_imgs = transform(imgs)

#         for i, (img, img_idx) in enumerate(zip(transformed_imgs, img_indices)):
#             # Get the actual file path using the index
#             img_path = index_to_path[img_idx]

#             # Extract the relative path from the dataset root
#             rel_path = os.path.relpath(img_path, dataset.root)
            
#             # Construct the output save path
#             save_path = os.path.join(output_dir, rel_path)

#             # Ensure the directory exists
#             os.makedirs(os.path.dirname(save_path), exist_ok=True)

#             # Convert tensor to PIL Image and save
#             img = transforms.ToPILImage()(img.squeeze(0).cpu())
#             img.save(save_path)

# Check and print the directories in the directory
def list_directories(directory):
    print(f"Directories in {directory}:")
    for root, dirs, _ in os.walk(directory):
        for dir_name in dirs:
            print(os.path.join(root, dir_name))

def create_tar_file(source_dir, output_tar_path):
    with tarfile.open(output_tar_path, 'w') as tar:
        tar.add(source_dir, arcname=os.path.basename(source_dir))
    print(f"Tar file created: {output_tar_path}")

def process_and_save_images(dataset, output_dir, transform, batch_size=32, num_workers=4):
    index_to_path = build_index_to_path_mapping(dataset)

    def custom_collate_fn(batch):
        imgs, targets = zip(*batch)  # Expect only images and targets
        imgs = torch.stack(imgs)
        return imgs, targets

    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=custom_collate_fn)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    for batch_idx, (imgs, _) in enumerate(data_loader):
        print(f'Working on batch: {batch_idx} from {len(data_loader)}')
        imgs = imgs.to(device)

        # Apply the transformation
        transformed_imgs = transform(imgs)

        for i, img in enumerate(transformed_imgs):
            # Get the index for the current image
            img_idx = batch_idx * batch_size + i

            # Get the actual file path using the index
            img_path = index_to_path[img_idx]

            # Extract the relative path from the dataset root
            rel_path = os.path.relpath(img_path, dataset.root)

            # Construct the output save path
            save_path = os.path.join(output_dir, rel_path)

            # Ensure the directory exists
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            # Convert tensor to PIL Image and save
            img = transforms.ToPILImage()(img.cpu())
            img.save(save_path)


            # Debugging output
        print(f"Saved: {save_path}")
    


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Negative-Attention')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--name', type=str, default=None, help='Experiment name')
    parser.add_argument('--max_epochs', type=int, default=None)
    parser.add_argument('--n_attention', action='store_true')
    parser.add_argument('--dataset', type=str, default='c10')
    parser.add_argument('--model_name', type=str, default='vit_tiny_4')
    parser.add_argument('--use_mix', action='store_true')
    parser.add_argument('--use_augmix', action='store_true')
    parser.add_argument('--samples_per_class', default=None, type=int)
    parser.add_argument('--dataset_dir', type=str, default=None)
    parser.add_argument('--wandb_dir', type=str, default=None)
    parser.add_argument('--accelerator', type=str, default="gpu")
    parser.add_argument('--devices', type=int, default=1)
    parser.add_argument('--wandb_tags', type=str, nargs='+', default=None)
    parser.add_argument('--image_surround', type=int, default=0)

    # Parse the command-line arguments
    args = parser.parse_args()

    # Get dataset from scratch partition
    if args.dataset_dir is not None:
        args.dataset_dir = os.path.join('../../../', args.dataset_dir)

    # Setup
    img_sz = 224
    border = 16
    # output_dir = os.path.join(args.dataset_dir, "IN200_Surround")
    output_dir = '../../../scratch/p315895/datasets/IN200-S'

    # Get dataset class and extract attributes
    dataset_class = get_dataset('in200')
    img_sz = dataset_class.image_size
    num_classes = dataset_class.num_classes

  
    transform = transforms.Compose([
        transforms.RandomResizedCrop(img_sz, antialias=True),  # Random crop and resize
        transforms.ToTensor()  # Convert to a tensor
        ])

    t_dset = dataset_class(root=args.dataset_dir, train=True, transform=transform)

    surround_transform = SurroundTransform(t_dset, img_sz, border)

    # Process and save with batch processing
    process_and_save_images(t_dset, output_dir, surround_transform, batch_size=64, num_workers=8)

    # # Define the source and output tar paths
    # source_dir = "../../../tmp/dataset/IN200_Surround"
    # output_tar_path = "../../../tmp/dataset/IN200_Surround.tar"

    # # List directories
    # list_directories(source_dir)

    # # Create the tar archive
    # create_tar_file(source_dir, output_tar_path)

    # # Move the tar file to the scratch partition
    # os.system(f"mv {output_tar_path} ../../../scratch/p315895/datasets/")

    # print("Script finished.")

    # # Define the directory to archive and the output .tar file
    # directory_to_tar = "../../../tmp/datasets/IN200_Surround"
    # tar_output_path = "../../../scratch/p315895/datasets/IN200_Surround.tar"

    # def list_directories(directory):
    #     print(f"Directories in {directory}:")
    #     for root, dirs, _ in os.walk(directory):
    #         for dir_name in dirs:
    #             print(os.path.join(root, dir_name))

    # # List directories before tarring
    # list_directories(directory_to_tar)

    # # Create the tar archive
    # with tarfile.open(tar_output_path, "w") as tar:
    #     # Use os.walk to iterate through the directory
    #     for root, dirs, files in os.walk(directory_to_tar):
    #         # Add the directory to the tar file
    #         for dir_name in dirs:
    #             dir_path = os.path.join(root, dir_name)
    #             arcname = os.path.relpath(dir_path, directory_to_tar)
    #             tar.add(dir_path, arcname=arcname)
                
    #         # Add the files to the tar file
    #         for file_name in files:
    #             file_path = os.path.join(root, file_name)
    #             arcname = os.path.relpath(file_path, directory_to_tar)
    #             tar.add(file_path, arcname=arcname)

    # print(f"Tar file created: {tar_output_path}")