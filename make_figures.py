"""Build the report figures: real vs. generated grids and sample evolution over training (JPEG, small)."""
import argparse
import random
from pathlib import Path

from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def grid(images, ncol, size, pad=2):
    nrow = (len(images) + ncol - 1) // ncol
    canvas = Image.new("RGB", (ncol * (size + pad) + pad, nrow * (size + pad) + pad), "white")
    for i, im in enumerate(images):
        r, c = divmod(i, ncol)
        canvas.paste(im.resize((size, size), Image.BICUBIC), (pad + c * (size + pad), pad + r * (size + pad)))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--gen", required=True, help="folder of generated PNGs")
    ap.add_argument("--samples", required=True, help="runs/<name>/samples with step*.png 8x8 grids")
    ap.add_argument("--out", required=True)
    ap.add_argument("--img_size", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = args.img_size

    real_files = sorted(p for p in Path(args.real).rglob("*") if p.suffix.lower() in IMG_EXTS)
    random.Random(0).shuffle(real_files)
    real = [Image.open(p).convert("RGB").resize((s, s), Image.BICUBIC) for p in real_files[:32]]
    gen = [Image.open(p).convert("RGB") for p in sorted(Path(args.gen).glob("*.png"))[:32]]
    grid(real, 8, s).save(out / "real_grid.jpg", quality=90)
    grid(gen, 8, s).save(out / "gen_grid.jpg", quality=90)

    # first 8 tiles of each periodic sample grid (torchvision save_image: padding 2, nrow 8)
    rows = []
    for f in sorted(Path(args.samples).glob("step*.png")):
        g = Image.open(f).convert("RGB")
        rows += [g.crop((2 + c * (s + 2), 2, 2 + c * (s + 2) + s, 2 + s)) for c in range(8)]
    grid(rows, 8, s).save(out / "evolution.jpg", quality=90)
    print("saved", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
