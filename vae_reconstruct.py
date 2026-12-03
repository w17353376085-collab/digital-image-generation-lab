"""VAE image reconstruction. Example: python vae_reconstruct.py --image input.jpg"""

import argparse
import math
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_MODEL = PROJECT_ROOT / "models" / "sd-vae-ft-mse"
DEFAULT_MODEL = str(LOCAL_MODEL) if (LOCAL_MODEL / "config.json").exists() else "stabilityai/sd-vae-ft-mse"
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageOps


def main():
    parser = argparse.ArgumentParser(description="Encode and decode one image using a pretrained VAE.")
    parser.add_argument("--image", default=str(PROJECT_ROOT / "input.png"), help="Input image path")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "results"), help="Output directory")
    parser.add_argument("--size", type=int, default=512, help="Square input size, divisible by 8")
    parser.add_argument("--mode", choices=["sample", "mean"], default="sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face ID or local model directory")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 8:
        parser.error("--size must be a positive multiple of 8")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}. Loading VAE: {args.model}", flush=True)
    vae = AutoencoderKL.from_pretrained(args.model, torch_dtype=torch.float32).to(device)
    vae.eval()

    # Preserve aspect ratio, then center crop. Metrics use this exact model input.
    with Image.open(args.image) as opened:
        source = ImageOps.exif_transpose(opened).convert("RGB")
    source_size = source.size
    image = ImageOps.fit(source, (args.size, args.size), method=Image.Resampling.LANCZOS)
    image.save(out / "original_input.png")

    # HWC [0,255] -> NCHW [-1,1].
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0)
    x = (x * 2.0 - 1.0).to(device)

    with torch.inference_mode():
        print(f"Encoding image: {tuple(x.shape)}", flush=True)
        posterior = vae.encode(x).latent_dist
        torch.manual_seed(args.seed)
        z = posterior.sample() if args.mode == "sample" else posterior.mode()
        print(f"Decoding latent: {tuple(z.shape)}", flush=True)
        # This is a direct VAE round trip: no diffusion scaling or denoising.
        decoded = vae.decode(z).sample
        reconstructed = ((decoded / 2.0 + 0.5).clamp(0, 1)
                         .squeeze(0).permute(1, 2, 0).cpu().numpy())

    reconstructed_u8 = np.round(reconstructed * 255.0).astype(np.uint8)
    Image.fromarray(reconstructed_u8).save(out / "reconstruction.png")
    # Measure the saved 8-bit reconstruction against the saved model input.
    measured = reconstructed_u8.astype(np.float32) / 255.0
    mse = float(np.mean((pixels - measured) ** 2))
    psnr = -10.0 * math.log10(mse) if mse > 0 else math.inf

    torch.save({
        "z": z.cpu(),
        "mean": posterior.mean.cpu(),
        "logvar": posterior.logvar.cpu(),
        "model": args.model,
        "mode": args.mode,
        "seed": args.seed,
    }, out / "latents.pt")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image)
    axes[0].set_title(f"Original model input ({args.size} x {args.size})")
    axes[1].imshow(reconstructed_u8)
    axes[1].set_title(f"VAE reconstruction | PSNR: {psnr:.2f} dB")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)

    # Each latent channel is displayed with its own intensity range.
    channels = z[0].cpu().numpy()
    fig, axes = plt.subplots(1, len(channels), figsize=(3 * len(channels), 3), squeeze=False)
    for i, channel in enumerate(channels):
        axes[0, i].imshow(channel, cmap="gray")
        axes[0, i].set_title(f"Latent channel {i + 1}")
        axes[0, i].axis("off")
    fig.tight_layout()
    fig.savefig(out / "latent_channels.png", dpi=160)
    plt.close(fig)

    report = "\n".join([
        f"Model: {args.model}",
        f"Device: {device}",
        f"Source image size (width, height): {source_size}",
        "Preprocessing: EXIF orientation, RGB, aspect-preserving resize + center crop",
        f"Input shape (N,C,H,W): {tuple(x.shape)}",
        f"Posterior mean shape: {tuple(posterior.mean.shape)}",
        f"Posterior logvar shape: {tuple(posterior.logvar.shape)}",
        f"Latent z shape: {tuple(z.shape)}",
        f"Decoded shape: {tuple(decoded.shape)}",
        f"Latent selection: {args.mode}; seed: {args.seed}",
        "Metrics: saved model input vs saved reconstruction, RGB in [0,1]",
        f"MSE: {mse:.8f}",
        f"PSNR: {psnr:.4f} dB",
        f"Input scalar count: {x.numel()}",
        f"Latent scalar count: {z.numel()}",
        f"Input/latent scalar-count ratio: {x.numel() / z.numel():.2f}",
        "The scalar-count ratio is not an image file compression ratio.",
    ])
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nResults saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
