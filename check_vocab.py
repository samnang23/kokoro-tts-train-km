import json

with open("training/config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

vocab = config["vocab"]

all_chars = set()
with open("dataset/train_list.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line: continue
        parts = line.split("|")
        if len(parts) >= 2:
            all_chars.update(parts[1])

unknown = [c for c in all_chars if c not in vocab]
print("Unknown characters in train_list.txt:", unknown)
