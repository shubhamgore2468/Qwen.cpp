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

    model.eval()

    ids = torch.tensor([[1, 2, 3]])

    with torch.no_grad():
        output = model.generate(
            ids,
            max_new_tokens=10,
            do_sample=False
        )

    print(output[0].tolist())

if __name__ == "__main__":
    main()
