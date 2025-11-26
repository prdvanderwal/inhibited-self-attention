# DINO with Inhibited Self-Attention (ISA)

Modified DINO object detection framework with custom SimpleViT backbone and Inhibited Self-Attention mechanism.

## Key Modifications

- **Custom Backbone**: `SimpleVisionTransformer` with `CustomMultiheadAttention` (ISA) in `models/backbones/`
- **Backbone Integration**: Modified `models/dino/backbone.py` to support `simple_vit` via `SimpleViTWrapper`
- **Return Encoder Output**: Updated SimpleViT `forward` method to bypass classification head when needed

## Setup

1. **Build Deformable Attention** (required):
   ```bash
   cd models/dino/ops
   python setup.py build install
   cd ../../..
   ```

2. **Include Deformable Attention in PYTHONPATH**:
Make sure to change the  `export PYTHONPATH=$PYTHONPATH` in the sbatch files to include the directory where you build your Deformable Attention

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Bash scripts for training and evaluation on SLURM can be found in `scripts/`. 


## Notes

- **Pre-trained weights**: Define the pre-trained weights path in `scripts/train.sbatch` or `scripts/eval.sbatch`. 
- **Dataset format**: Use COCO-compatible format

