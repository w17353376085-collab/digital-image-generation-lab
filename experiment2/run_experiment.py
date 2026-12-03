"""Experiment 2: change only the text prompt; reuse the exact same noise."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
os.environ.setdefault("HF_HOME", str(PROJECT / ".cache" / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / ".cache"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if not cfg["prompt"].strip() or cfg["empty_prompt"] != "":
        raise ValueError("Use one nonempty prompt and one empty string.")
    if cfg["negative_prompt"] != "" or cfg["eta"] != 0.0:
        raise ValueError("This controlled experiment requires empty negatives and DDIM eta=0.")
    if cfg["scheduler"] != "DDIMScheduler":
        raise ValueError("This experiment is configured for DDIMScheduler.")
    if cfg["width"] % 8 or cfg["height"] % 8:
        raise ValueError("Image dimensions must be divisible by 8.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").write_text("", encoding="utf-8")

    def log(message):
        line = str(message)
        print(line, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    if args.device != "auto":
        device = args.device
    else:
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    model_path = PROJECT / "models" / "stable-diffusion-v1-5"
    log("EXPERIMENT 2: PROMPT vs EMPTY PROMPT")
    log(f"Model: {cfg['model_id']} | revision: {cfg['model_revision']}")
    log(f"Device: {device} | dtype: {dtype}")
    log(f"Prompt A: {cfg['prompt']}")
    log('Prompt B: "" | negative prompt for BOTH: ""')
    log(f"Settings: seed={cfg['seed']}, size={cfg['width']}x{cfg['height']}, "
        f"steps={cfg['num_inference_steps']}, CFG={cfg['guidance_scale']}, DDIM eta=0")
    log("[1/4] Loading the local pretrained text-to-image pipeline...")
    start = time.perf_counter()
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model_path), variant=cfg["model_variant"], torch_dtype=dtype,
        use_safetensors=True, local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    scheduler_config = dict(scheduler.config)
    scheduler.save_pretrained(out / "scheduler")

    # Draw ONCE on CPU, then cast identically for BOTH generation calls.
    noise_shape = (1, pipe.unet.config.in_channels,
                   cfg["height"] // pipe.vae_scale_factor,
                   cfg["width"] // pipe.vae_scale_factor)
    rng = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    original_noise = torch.randn(noise_shape, generator=rng, dtype=torch.float32)
    shared_noise = original_noise.to(dtype=dtype)
    noise_a, noise_b = shared_noise.clone(), shared_noise.clone()
    same_noise = torch.equal(noise_a, noise_b)
    assert same_noise, "The two conditions must use identical initial noise."
    digest = tensor_hash(shared_noise)
    torch.save({"original_float32_noise": original_noise,
                "effective_noise": shared_noise, "seed": cfg["seed"],
                "effective_noise_sha256": digest}, out / "shared_noise.pt")
    log(f"[2/4] Shared initial noise shape: {tuple(shared_noise.shape)}")
    log(f"torch.equal(noise_A, noise_B): {same_noise}")
    log(f"Noise A SHA-256: {tensor_hash(noise_a)}")
    log(f"Noise B SHA-256: {tensor_hash(noise_b)}")

    fig, axes = plt.subplots(1, noise_shape[1], figsize=(12, 3), squeeze=False)
    for i in range(noise_shape[1]):
        axes[0, i].imshow(shared_noise[0, i].float().numpy(), cmap="gray", vmin=-3, vmax=3)
        axes[0, i].set_title(f"Noise channel {i + 1}")
        axes[0, i].axis("off")
    fig.tight_layout()
    fig.savefig(out / "initial_noise.png", dpi=160)
    plt.close(fig)

    metadata = dict(cfg)
    metadata.update({"started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                     "device": device, "dtype": str(dtype),
                     "noise_shape": list(noise_shape), "same_initial_noise": same_noise,
                     "noise_A_sha256": digest, "noise_B_sha256": digest,
                     "versions": {name: importlib.metadata.version(name) for name in
                                  ["torch", "diffusers", "transformers", "huggingface-hub"]}})
    (out / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    images, flags, durations = [], [], []
    for label, prompt, noise, filename in [
        ("A / WITH PROMPT", cfg["prompt"], noise_a, "with_prompt.png"),
        ("B / EMPTY PROMPT", cfg["empty_prompt"], noise_b, "empty_prompt.png"),
    ]:
        log(f"[3/4] Generating {label}")
        # Reset the scheduler and RNG; eta=0 introduces no extra sampling noise.
        pipe.scheduler = DDIMScheduler.from_config(scheduler_config)

        def progress(_pipeline, step_index, _timestep, callback_kwargs):
            step = step_index + 1
            if step == 1 or step % 5 == 0 or step == cfg["num_inference_steps"]:
                log(f"  {label}: denoising step {step}/{cfg['num_inference_steps']}")
            return callback_kwargs

        t0 = time.perf_counter()
        with torch.inference_mode():
            result = pipe(
                prompt=prompt, negative_prompt=cfg["negative_prompt"],
                height=cfg["height"], width=cfg["width"],
                num_inference_steps=cfg["num_inference_steps"],
                guidance_scale=cfg["guidance_scale"], eta=cfg["eta"],
                latents=noise.to(device=device).clone(),
                generator=torch.Generator(device="cpu").manual_seed(cfg["seed"]),
                callback_on_step_end=progress,
                callback_on_step_end_tensor_inputs=[],
            )
        images.append(result.images[0])
        flags.append(result.nsfw_content_detected)
        durations.append(round(time.perf_counter() - t0, 2))
        images[-1].save(out / filename)
        log(f"Saved {filename} | {durations[-1]:.2f} s | safety check: {flags[-1]}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, image, title in zip(axes, images, ["A: With prompt", 'B: Empty prompt ("")']):
        ax.imshow(image)
        ax.set_title(title, fontsize=18)
        ax.axis("off")
    fig.suptitle(f"Same initial noise | seed={cfg['seed']} | DDIM | "
                 f"steps={cfg['num_inference_steps']} | CFG={cfg['guidance_scale']}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    metadata.update({"generation_seconds": durations, "safety_check_flags": flags,
                     "total_seconds": round(time.perf_counter() - start, 2),
                     "output_image_sha256": {
                         name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                         for name in ["with_prompt.png", "empty_prompt.png"]}})
    (out / "settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    log("[4/4] COMPLETE: comparison.png, settings.json and shared_noise.pt saved.")
    log("Only the positive prompt changed; the starting noise and all generation settings were held fixed.")
    log(f"Output directory: {out}")


if __name__ == "__main__":
    main()
