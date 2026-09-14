from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
import json

MODEL = "Qwen/Qwen3-0.6B"
OUT = "weights"

os.makedirs(OUT, exist_ok=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.float32
)

state = model.state_dict()

metadata = {}

for name, tensor in state.items():
    tensor = tensor.detach().cpu().float().contiguous()

    filename = name.replace(".", "_") + ".bin"
    path = os.path.join(OUT, filename)

    tensor.numpy().tofile(path)

    metadata[name] = {
        "file": filename,
        "shape": list(tensor.shape)
    }

with open(os.path.join(OUT, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("exported", len(state), "tensors")

tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.save_pretrained("tokenizer")

print("Tokenizer exported")
