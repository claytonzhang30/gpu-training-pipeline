# GPU Training Pipeline

End-to-end ML training pipeline optimized for GPU workloads.

## Features
- Mixed precision training (FP16/BF16)
- Distributed data parallel (DDP)
- Gradient accumulation
- Checkpointing & resume
- Weights & Biases integration

## Supported Hardware
- NVIDIA (CUDA)
- AMD (ROCm)

## Run
```bash
pip install -r requirements.txt
torchrun --nproc_per_node=4 train.py --config configs/base.yaml
```
