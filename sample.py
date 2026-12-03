"""Generate images from a trained checkpoint (EMA weights), sharded across GPUs with torchrun."""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torchvision.utils import save_image

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet

if os.environ.get("DISABLE_CUDNN"):  # cuDNN on our H20 image is broken (missing libcublas.so.11)
    torch.backends.cudnn.enabled = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=250)
    ap.add_argument("--sampler", choices=["ddpm", "ddim"], default="ddpm")
    ap.add_argument("--ddim_steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--grid", type=int, default=64, help="also save a grid of the first N images")
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda")
    torch.manual_seed(args.seed + rank)

    ck = torch.load(args.ckpt, map_location=device)
    a = ck["args"]
    model = UNet(a["img_size"], base_ch=a["base_ch"], ch_mult=tuple(map(int, a["ch_mult"].split(","))),
                 dropout=0.0).to(device).eval()
    model.load_state_dict(ck["ema"])
    diff = GaussianDiffusion(a["T"], a["schedule"], device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = list(range(rank, args.n, world))
    for s in range(0, len(idx), args.batch_size):
        ids = idx[s:s + args.batch_size]
        shape = (len(ids), 3, a["img_size"], a["img_size"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.sampler == "ddpm":
                x = diff.p_sample_loop(model, shape, device)
            else:
                x = diff.ddim_sample_loop(model, shape, device, steps=args.ddim_steps)
        x = (x.float() * 0.5 + 0.5).clamp(0, 1)
        for i, img in zip(ids, x):
            save_image(img, out / f"{i:05d}.png")
        if rank == 0:
            print(f"rank0 {s + len(ids)}/{len(idx)}", flush=True)
    if ddp:
        dist.barrier()
    if rank == 0 and args.grid:
        from PIL import Image
        import torchvision.transforms.functional as TF
        imgs = [TF.to_tensor(Image.open(out / f"{i:05d}.png")) for i in range(min(args.grid, args.n))]
        save_image(torch.stack(imgs), out.parent / f"{out.name}_grid.png", nrow=8)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
