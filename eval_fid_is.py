"""FID and Inception Score with PyTorch-Ignite, following
https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/ (images bilinearly resized to 299x299, values in [0, 1])."""
import argparse
import json
from pathlib import Path

import torch
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class Folder(Dataset):
    """Images resized to the training resolution (center crop), then to 299 as in the ignite blog."""

    def __init__(self, root, size, limit=None):
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS)[:limit]
        self.tf = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = self.tf(Image.open(self.files[i]).convert("RGB"))
        return transforms.ToTensor()(img.resize((299, 299), Image.BILINEAR))


class Paired(Dataset):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return self.a[i], self.b[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--img_size", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cuda")

    real = Folder(args.real, args.img_size)
    fake = Folder(args.fake, args.img_size)
    n = min(len(real), len(fake))
    real.files, fake.files = real.files[:n], fake.files[:n]
    print(f"evaluating {n} real vs {n} generated images", flush=True)
    pairs = Paired(fake, real)
    dl = DataLoader(pairs, batch_size=args.batch_size, num_workers=8)

    fid = FID(device=device)
    is_fake = InceptionScore(device=device, output_transform=lambda x: x[0])
    is_real = InceptionScore(device=device, output_transform=lambda x: x[1])

    def step(engine, batch):
        fake_b, real_b = batch
        return fake_b.to(device), real_b.to(device)

    evaluator = Engine(step)
    fid.attach(evaluator, "fid")
    is_fake.attach(evaluator, "is")
    is_real.attach(evaluator, "is_real")
    evaluator.run(dl, max_epochs=1)
    res = {**{k: float(v) for k, v in evaluator.state.metrics.items()}, "n": n}
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
