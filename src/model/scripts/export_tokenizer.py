import json
import os
import sys

TOKENIZER_JSON = "tokenizer.json"
OUT_DIR = "weights"


def main():
    if not os.path.exists(TOKENIZER_JSON):
        sys.exit(f"not found: {TOKENIZER_JSON} (run from the dir holding your downloaded tokenizer files)")

    with open(TOKENIZER_JSON, encoding="utf-8") as f:
        data = json.load(f)

    model = data["model"]
    vocab = model["vocab"]
    merges = model["merges"]

    os.makedirs(OUT_DIR, exist_ok=True)

    vocab_path = os.path.join(OUT_DIR, "vocab.txt")
    with open(vocab_path, "w", encoding="utf-8") as f:
        for token, token_id in vocab.items():
            f.write(f"{token}\t{token_id}\n")

    merges_path = os.path.join(OUT_DIR, "merges.txt")
    with open(merges_path, "w", encoding="utf-8") as f:
        for merge in merges:
            # HF tokenizer.json encodes each merge either as "left right"
            # or as ["left", "right"] depending on tokenizers library version.
            if isinstance(merge, str):
                left, right = merge.split(" ", 1)
            else:
                left, right = merge
            f.write(f"{left} {right}\n")

    print(f"wrote {len(vocab)} vocab entries -> {vocab_path}")
    print(f"wrote {len(merges)} merges -> {merges_path}")


if __name__ == "__main__":
    main()
