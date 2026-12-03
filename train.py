"""Train a DDPM on the histopathology images. Single GPU or `torchrun --nproc_per_node=N`."""
import argparse
import copy
import csv
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torchvision.utils import save_image

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet

if os.environ.get("DISABLE_CUDNN"):  # cuDNN on our H20 image is broken (missing libcublas.so.11)
    torch.backends.cudnn.enabled = False

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class ImageFolderFlat(Dataset):
    def __init__(self, root, size):
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS)
        if not self.files:
            raise FileNotFoundError(f"no images under {root}")
        self.tf = transforms.Compose([
            transforms.Resize(size),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),  # tissue patches have no canonical orientation
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs/ddpm64")
    ap.add_argument("--img_size", type=int, default=64)
    ap.add_argument("--base_ch", type=int, default=128)
    ap.add_argument("--ch_mult", default="1,2,2,4")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--schedule", default="linear")
    ap.add_argument("--batch_size", type=int, default=64, help="per GPU")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--sample_every", type=int, default=10_000)
    ap.add_argument("--ckpt_every", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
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
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out = Path(args.out)
    if rank == 0:
        (out / "samples").mkdir(parents=True, exist_ok=True)
        json.dump({**vars(args), "world_size": world}, open(out / "config.json", "w"), indent=2)

    ds = ImageFolderFlat(args.data, args.img_size)
    sampler = DistributedSampler(ds, shuffle=True) if ddp else None
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                    num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)

    model = UNet(args.img_size, base_ch=args.base_ch, ch_mult=tuple(map(int, args.ch_mult.split(","))),
                 dropout=args.dropout).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if rank == 0:
        n = sum(p.numel() for p in model.parameters())
        print(f"{len(ds)} images, {n / 1e6:.1f}M params, world={world}", flush=True)
    net = torch.nn.parallel.DistributedDataParallel(model) if ddp else model
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    diff = GaussianDiffusion(args.T, args.schedule, device)

    step, start = 0, 0
    ckpt_path = out / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = start = ck["step"]
        if rank == 0:
            print(f"resumed from step {step}", flush=True)

    log_f = open(out / "loss.csv", "a", newline="") if rank == 0 else None
    writer = csv.writer(log_f) if log_f else None
    if writer and start == 0:
        writer.writerow(["step", "loss", "lr", "sec"])
    t0, run_loss, n_loss, epoch = time.time(), 0.0, 0, 0
    while step < args.steps:
        if sampler:
            sampler.set_epoch(epoch)
        epoch += 1
        for x in dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = diff.loss(net, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - args.ema)
            step += 1
            run_loss += loss.item(); n_loss += 1

            if step % args.log_every == 0:
                avg = torch.tensor(run_loss / n_loss, device=device)
                if ddp:
                    dist.all_reduce(avg); avg /= world
                if rank == 0:
                    writer.writerow([step, f"{avg.item():.6f}", f"{sched.get_last_lr()[0]:.2e}", f"{time.time() - t0:.0f}"])
                    log_f.flush()
                    print(f"step {step} loss {avg.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
                run_loss, n_loss = 0.0, 0
            if rank == 0 and step % args.sample_every == 0:
                imgs = diff.ddim_sample_loop(ema, (64, 3, args.img_size, args.img_size), device, steps=100)
                save_image(imgs * 0.5 + 0.5, out / "samples" / f"step{step:07d}.png", nrow=8)
            if rank == 0 and (step % args.ckpt_every == 0 or step == args.steps):
                torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "step": step, "args": vars(args)}, ckpt_path)
            if step >= args.steps:
                break
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
