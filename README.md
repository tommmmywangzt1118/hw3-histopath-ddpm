# Denoising Diffusion on Histopathology Images (Homework 3)

A from-scratch DDPM (Ho et al., 2020) trained on the Kaggle
[Histopathology collection](https://www.kaggle.com/datasets/rushilprajapati/data-final) (5,179 images),
evaluated with FID and Inception Score via [PyTorch-Ignite](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/).

## Layout
| File | Purpose |
|---|---|
| `ddpm/model.py` | U-Net noise predictor (ResBlocks, self-attention at 16×16, sinusoidal time embedding) |
| `ddpm/diffusion.py` | Forward process, ε-prediction loss, ancestral DDPM sampler and DDIM sampler |
| `train.py` | Training loop with EMA, warmup, bf16 autocast, DDP via `torchrun`, resumable checkpoints |
| `sample.py` | Generate images from the EMA weights (multi-GPU) |
| `eval_fid_is.py` | FID / IS with `ignite.metrics` (bilinear resize to 299×299, as in the Ignite blog) |
| `plot_loss.py` | Training-loss curve from `loss.csv` |

## Usage
```bash
pip install -r requirements.txt
# train on 8 GPUs
torchrun --nproc_per_node=8 train.py --data data/Histopathology --out runs/ddpm64
# sample 5,000 images with 1000-step ancestral sampling
torchrun --nproc_per_node=8 -- sample.py  # `--` stops torchrun parsing --n --ckpt runs/ddpm64/last.pt --out runs/ddpm64/gen
# FID / IS against the real images
python eval_fid_is.py --real data/Histopathology --fake runs/ddpm64/gen --out runs/ddpm64/metrics.json --batch_size 8  # small /dev/shm
python plot_loss.py --csv runs/ddpm64/loss.csv --out runs/ddpm64/loss.png
```

## Results (64×64, 40k steps, 8×H20)
| Sampler | NFE | IS ↑ | FID (Ignite default) ↓ | FID (2048-d pool) ↓ |
|---|---|---|---|---|
| DDPM ancestral | 1000 | 2.55 | 0.060 | 44.6 |
| DDIM (η=0) | 100 | 1.90 | 0.069 | 98.6 |

IS of real images: 2.94. Ignite's default `FID()` compares InceptionV3 softmax outputs, hence the small values.
Raw numbers, training config and loss log are in `results/`; the report source is in `report/`.
