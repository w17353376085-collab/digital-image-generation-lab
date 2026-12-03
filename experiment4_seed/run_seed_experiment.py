"""Advanced experiment: change only the random seed, from 42 to 123."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
REFERENCE = PROJECT / "experiment2" / "results"
os.environ.setdefault("HF_HOME", str(PROJECT / ".cache" / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT / ".cache"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from diffusers import DDIMScheduler, StableDiffusionPipeline


def tensor_hash(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    reference = json.loads((REFERENCE / "settings.json").read_text(encoding="utf-8"))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").write_text("", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(str(message) + "\n")

    fixed_keys = ["model_id", "model_revision", "model_variant", "prompt",
                  "negative_prompt", "width", "height", "num_inference_steps",
                  "guidance_scale", "scheduler", "eta"]
    assert cfg["selected_factor"] == "random_seed"
    assert cfg["baseline_seed"] == reference["seed"]
    assert cfg["changed_seed"] != cfg["baseline_seed"]
    assert cfg["scheduler"] == "DDIMScheduler" and cfg["eta"] == 0
    checks = {key: cfg[key] == reference[key] for key in fixed_keys}
    assert all(checks.values()), "A condition other than the seed was changed."
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    versions = {name: importlib.metadata.version(name) for name in reference["versions"]}
    assert device == reference["device"] and str(dtype) == reference["dtype"], \
        "Use the same device and precision as the original experiment (VS Code / MPS)."
    assert versions == reference["versions"], "The software environment changed."
    log("ADVANCED EXPERIMENT: CHANGE ONLY RANDOM SEED")
    log(f"Seeds: baseline={cfg['baseline_seed']} -> changed={cfg['changed_seed']}")
    log(f"Prompt BOTH: {cfg['prompt']}")
    log(f"Fixed: {cfg['width']}x{cfg['height']}, DDIM, "
        f"steps={cfg['num_inference_steps']}, CFG={cfg['guidance_scale']}, eta=0")
    log(f"Device BOTH: {device} | dtype BOTH: {dtype}")
    log(f"All {len(checks)} fixed conditions match experiment 2: {all(checks.values())}")
    model = PROJECT / "models" / "stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model), variant=cfg["model_variant"], torch_dtype=dtype,
        use_safetensors=True, local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    scheduler_config = dict(scheduler.config)
    scheduler.save_pretrained(out / "scheduler")

    # Only the seed differs. Each seed selects its own initial Gaussian noise.
    shape = (1, pipe.unet.config.in_channels,
             cfg["height"] // pipe.vae_scale_factor, cfg["width"] // pipe.vae_scale_factor)
    seeds = [cfg["baseline_seed"], cfg["changed_seed"]]
    noises = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)
        noises.append(noise)
        torch.save({"seed": seed, "effective_noise": noise,
                    "sha256": tensor_hash(noise)}, out / f"noise_seed_{seed}.pt")
        log(f"Seed {seed} | noise {tuple(noise.shape)} | SHA-256: {tensor_hash(noise)}")
    different_noise = not torch.equal(noises[0], noises[1])
    assert different_noise
    old_noise = torch.load(REFERENCE / "shared_noise.pt", map_location="cpu", weights_only=True)
    baseline_noise_matches = torch.equal(noises[0], old_noise["effective_noise"])
    assert baseline_noise_matches
    log(f"Two seeds produce DIFFERENT initial noise: {different_noise}")
    log(f"Seed 42 noise exactly matches original baseline: {baseline_noise_matches}")
    settings = dict(cfg)
    settings.update({"recorded_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                     "device": device, "dtype": str(dtype), "versions": versions,
                     "fixed_condition_checks": checks, "noise_shape": list(shape),
                     "noise_sha256": {str(s): tensor_hash(n) for s, n in zip(seeds, noises)},
                     "different_initial_noise": different_noise,
                     "baseline_noise_matches_original": baseline_noise_matches})
    (out / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

    images, durations, safety_flags = [], [], []
    for seed, noise in zip(seeds, noises):
        # Reset exactly the same sampler; keep the prompt and every setting fixed.
        pipe.scheduler = DDIMScheduler.from_config(scheduler_config)
        log(f"GENERATING seed={seed}")

        def progress(_pipe, step_index, _timestep, callback_kwargs):
            step = step_index + 1
            if step == 1 or step % 5 == 0:
                log(f"  seed={seed}: step {step}/{cfg['num_inference_steps']}")
            return callback_kwargs

        started = time.perf_counter()
        with torch.inference_mode():
            result = pipe(
                prompt=cfg["prompt"], negative_prompt=cfg["negative_prompt"],
                height=cfg["height"], width=cfg["width"],
                num_inference_steps=cfg["num_inference_steps"],
                guidance_scale=cfg["guidance_scale"], eta=cfg["eta"],
                latents=noise.to(device).clone(),
                generator=torch.Generator(device="cpu").manual_seed(seed),
                callback_on_step_end=progress, callback_on_step_end_tensor_inputs=[],
            )
        images.append(result.images[0])
        durations.append(round(time.perf_counter() - started, 2))
        safety_flags.append(result.nsfw_content_detected)
        images[-1].save(out / f"seed_{seed}.png")
        log(f"SAVED seed_{seed}.png | {durations[-1]} s | safety: {safety_flags[-1]}")

    # Compare the rerun baseline with the actual saved image from experiment 2.
    shutil.copy2(REFERENCE / "with_prompt.png", out / "original_baseline_seed_42.png")
    previous = np.asarray(Image.open(out / "original_baseline_seed_42.png").convert("RGB"))
    repeated = np.asarray(images[0])
    repeat_check = {"exact_pixel_match": bool(np.array_equal(previous, repeated)),
                    "max_pixel_difference_0_255": int(np.abs(previous.astype(int) - repeated.astype(int)).max())}
    log(f"Baseline image reproduction check: {repeat_check}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, image, seed in zip(axes, images, seeds):
        ax.imshow(image)
        ax.set_title(f"Seed {seed}" + (" (baseline)" if seed == seeds[0] else " (changed)"), fontsize=18)
        ax.axis("off")
    fig.suptitle(f"Same prompt and settings | only seed changes | DDIM {cfg['num_inference_steps']} steps | CFG {cfg['guidance_scale']}", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "seed_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, shape[1], figsize=(12, 6), squeeze=False)
    for row, (seed, noise) in enumerate(zip(seeds, noises)):
        for channel in range(shape[1]):
            axes[row, channel].imshow(noise[0, channel].float().numpy(), cmap="gray", vmin=-3, vmax=3)
            axes[row, channel].set_title(f"Seed {seed}, channel {channel + 1}")
            axes[row, channel].axis("off")
    fig.tight_layout()
    fig.savefig(out / "noise_comparison.png", dpi=160)
    plt.close(fig)
    settings.update({"generation_seconds": durations, "safety_check_flags": safety_flags,
                     "baseline_image_reproduction": repeat_check,
                     "image_sha256": {str(s): hashlib.sha256((out / f"seed_{s}.png").read_bytes()).hexdigest() for s in seeds}})
    (out / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    log("COMPLETE: seed_comparison.png, noise_comparison.png and settings.json saved.")
    log("ONLY RANDOM SEED CHANGED: prompt, model, sampler, steps, CFG, size, device and precision stayed fixed.")


if __name__ == "__main__":
    main()
