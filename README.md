# Inhibited Self-Attention (ISA)
This repository contains the code for the paper "Inhibition is What You Also Need: Sharpening Vision Transformer Focus through Inhibited Self-Attention", which is currently under submission.

## Introduction
We introduced Inhibited Self-Attention, a novel drop-in attention mechanism that enhances selectivity in Vision Transformers. We redesigned the self-attention mechanism by integrating an inhibitory process that sharpens the focus of self-attention to objects of interest, thus increasing the reliability of vision models. By leveraging negative attention scores, typically discarded by the _Softmax_ function, our approach applies contextual inhibition to suppress irrelevant features, thus sharpening attention on objects of interest.

## Schematic

<img align="center" src="assets/schematic.png" width="1000">

## Contents

This directory includes a reference implementation in PyTorch of the augmentation method used in AFA.

We also include PyTorch re-implementations of AFA on both CIFAR-10/100 and ImageNet which both support training and evaluation on CIFAR-10/100-C and ImageNet-C.

## Experiment Setups

The following snippets are an example of how to use the ConfigBuilder to create a config object

```python

experiments = [
    # This creates the experimental setup for training ImageNet using ResNet50-Dubin model
    # The training is done with the AFA attack and the mean strength is set to 10 and the minimum strength is set to 0
    # It does not use JSD and so defaults to use of ACE loss as there is an attack specified
    # It does not use mix like CutMix or MixUp
    # No other augmentations are used
    {
        'ds': 'in', 'm': 'rn50dubin', 'use_jsd': False,
        'use_prime': False, 'use_augmix': False, 'in_mix': False, 'use_mix': False,
        'use_fourier': False, 'use_apr': False, 'attack': 'afa', 'min_str': 0., 'mean_str': 10.,
    },

    # This creates the experimental setup for training ImageNet using CCT model
    # The training is done with the AFA attack and the mean strength is set to 10 and the minimum strength is set to 0
    # It does not use JSD and so defaults to use of ACE loss as there is an attack specified
    # It uses mix like CutMix or MixUp
    # It uses AugMix besides the AFA augmentation
    {
        'ds': 'in', 'm': 'cct_14_7x2_224', 'use_jsd': False,
        'use_prime': False, 'use_augmix': True, 'in_mix': False, 'use_mix': True,
        'use_fourier': False, 'use_apr': False, 'attack': 'afa', 'min_str': 0., 'mean_str': 10.,
    },
]
```

The ```experiment``` variable is a list of dictionaries, each dictionary represents an experimental setup.
Specify the ```experiment``` list in the ```main.py``` file and run the file to start the experiments.

Look at ```config_utils.py``` for more details on the ConfigBuilder class and experimental setups.

## Running the Experiments

First install the requirements using the following command:
```bash
pip install -r requirements.txt
```

Then, construct the config object using the ConfigBuilder class and specify the experiments in the ```main.py``` file.
This is shown above.

To run the experiments, use the following command:
```bash
python main.py
```

## Requirements
- PyTorch
- Numpy
- Matplotlib
- einops, opt_einsum
- tqdm
- ml-collections
- torchvision
- pytorch_lightning
- wandb
- torchmetrics
- thop

## Pretrained Models
The process to load pretrained models for ImageNet can be found [here](./pretrained) using the ```load_weights.py``` script.

## Evaluations
We refer to: [CorruptionBenchCV](https://github.com/nis-research/CorruptionBenchCV) for the corruption benchmark tests on ImageNet-C, ImageNet-\bar{C}, ImageNet-3DCC and ImageNet-P, and the [ImageNet-v2](https://github.com/modestyachts/ImageNetV2) and [ImageNet-R](https://github.com/hendrycks/imagenet-r) for the OOD tests.

The Fourier heatmaps of models are plotted using [this repository](https://github.com/gatheluck/FourierHeatmap).

## Citation
If you find this repository useful, please consider citing our paper:
```
@article{afamar2024,
	author = {Vaish, Puru and Wang, Shunxin and Strisciuglio, Nicola},
	title = {{Fourier-basis Functions to Bridge Augmentation Gap: Rethinking Frequency Augmentation in Image Classification}},
	journal = {arXiv},
	year = {2024},
	month = mar,
	eprint = {2403.01944},
	doi = {10.48550/arXiv.2403.01944}
}
```

## License
This repository is released under the MIT License. See [LICENSE](./LICENSE) for more details.
