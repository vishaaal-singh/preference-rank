"""Convert the pinned Microsoft checkpoint to safetensors after checksum validation."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForSequenceClassification

from .transformer_data import CLASS_NAMES, MODEL_ID, MODEL_REVISION, load_tokenizer

WEIGHT_SHA = "d4b0ebcc7799a2c2dde1a39199cb0ed709f2c6b63a48b8c05133b77955f271a9"
TOKENIZER_SHA = "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd"


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def convert(checkpoint):
    source = checkpoint / "pytorch_model.bin"
    if digest(source) != WEIGHT_SHA or digest(checkpoint / "spm.model") != TOKENIZER_SHA:
        raise ValueError("Pinned source checksum mismatch")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(t, torch.Tensor) for t in state.values()):
        raise ValueError("Expected a tensor-only model state dict")
    # Clone to remove any aliased storage while preserving values and dtypes.
    safe = checkpoint / "model.safetensors"
    save_file({name: value.detach().contiguous().clone() for name, value in state.items()},
              safe, metadata={"format": "pt"})

    torch.manual_seed(42)
    tokenizer = load_tokenizer(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, num_labels=3,
        id2label=CLASS_NAMES, label2id={name: label for label, name in CLASS_NAMES.items()},
        trust_remote_code=False,
    )
    model.eval()
    with torch.inference_mode():
        output = model(**tokenizer("Synthetic offline-loading check", return_tensors="pt"))
    if output.logits.shape != (1, 3) or not torch.isfinite(output.logits).all():
        raise ValueError("Offline CPU smoke test failed")
    files = ("config.json", "tokenizer_config.json", "spm.model", "model.safetensors")
    manifest = {
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "source_pytorch_sha256": WEIGHT_SHA,
        "files": {name: digest(checkpoint / name) for name in files},
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "torch": torch.__version__,
        "tokenizer": type(tokenizer).__name__,
        "cpu_logits_finite": True,
    }
    (checkpoint / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                        encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/deberta-v3-small"))
    convert(parser.parse_args().checkpoint)
