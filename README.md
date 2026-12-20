# Inhibited Self-Attention (ISA)
This repository contains the code for the paper "Inhibited Self-Attention: Sharpening Focus in Vision Transformers", which is currently under submission. Paper can be found here: https://arxiv.org/abs/2607.12881

## Introduction
We introduced Inhibited Self-Attention, a novel drop-in attention mechanism that enhances selectivity in Vision Transformers. We redesigned the self-attention mechanism by integrating an inhibitory process that sharpens the focus of self-attention to objects of interest, thus increasing the reliability of vision models. By leveraging negative attention scores, typically discarded by the _Softmax_ function, our approach applies contextual inhibition to suppress irrelevant features, thus sharpening attention on objects of interest.

## Schematic

<img align="center" src="assets/schematic.png" width="1000">

## Contents

This directory includes a reference implementation in PyTorch of Inhibited Self-Attention.

We also include a PyTorch implementation of ISA for DINO. 

## Experiment Setups


## Running the Experiments

First install the requirements using the following command:
```bash
pip install -r requirements.txt
```

Make sure the dataset is available in ```DATASET_DIR```, which can be defined in ```main.sbatch```.

To run the experiments in a SLURM environment, use the following command:
```bash
sbatch main.sbatch
```

## Requirements
- numpy
- Pillow
- PyYAML
- PyTorch
- torchvision
- timm
- torchmetrics
- scikit_learn
- scipy
- tqdm
- wandb
- pycocotools

## Attention Visualisations
Attention visualisations and Attention-on-Object were calculated using a batched adaptation of [Transformer-Explainability](https://github.com/hila-chefer/Transformer-Explainability). 

## License
This repository is released under the MIT License. See [LICENSE](./LICENSE) for more details.

