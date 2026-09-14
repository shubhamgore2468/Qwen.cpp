from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

text = "Hello, how are you?"

ids = tok.encode(text, add_special_tokens=True)

print(ids)
