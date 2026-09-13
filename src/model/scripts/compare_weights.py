import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-0.6B"
WEIGHTS_DIR = "weights"


def load_exported(meta_entry, weights_dir):
    path = os.path.join(weights_dir, meta_entry["file"])
    arr = np.fromfile(path, dtype=np.float32)
    return arr.reshape(meta_entry["shape"])


def main():
    metadata_path = os.path.join(WEIGHTS_DIR, "metadata.json")
    with open(metadata_path) as f:
        metadata = json.load(f)

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    state = model.state_dict()

    ok = True

    for name, tensor in state.items():
        if name not in metadata:
            print(f"MISSING in export: {name}")
            ok = False
            continue

        expected = tensor.detach().cpu().float().numpy()
        actual = load_exported(metadata[name], WEIGHTS_DIR)

        if expected.shape != actual.shape:
            print(f"SHAPE MISMATCH {name}: hf={expected.shape} exported={actual.shape}")
            ok = False
            continue

        if not np.allclose(expected, actual, atol=1e-6, rtol=0):
            max_diff = np.abs(expected - actual).max()
            print(f"VALUE MISMATCH {name}: max_diff={max_diff}")
            ok = False

    extra = set(metadata.keys()) - set(state.keys())
    for name in extra:
        print(f"EXTRA in export (not in HF state_dict): {name}")

    if ok and not extra:
        print(f"OK: all {len(state)} tensors match")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
