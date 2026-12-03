"""Download only the pinned SD 1.5 fp16 pipeline files used by this experiment."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE.parent / ".cache" / "huggingface"))
from huggingface_hub import snapshot_download

cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
files = [
    "model_index.json", "feature_extractor/preprocessor_config.json",
    "safety_checker/config.json", "safety_checker/model.fp16.safetensors",
    "scheduler/scheduler_config.json", "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors", "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json", "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
destination = HERE.parent / "models" / "stable-diffusion-v1-5"
print(f"Downloading {cfg['model_id']} at revision {cfg['model_revision']}", flush=True)
snapshot_download(repo_id=cfg["model_id"], revision=cfg["model_revision"],
                  allow_patterns=files, local_dir=destination, max_workers=4)
manifest = {"model_id": cfg["model_id"], "revision": cfg["model_revision"],
            "files": {name: (destination / name).stat().st_size for name in files}}
(destination / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Model ready:", destination, flush=True)
