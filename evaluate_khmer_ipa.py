import subprocess
import importlib.util
from khmerphonemizer import phonemize

# Extract original kokoro_symbols.py from git
subprocess.run(["git", "checkout", "--", "kokoro_symbols.py"], cwd="StyleTTS2")

# Load it
spec = importlib.util.spec_from_file_location("kokoro_symbols", "StyleTTS2/kokoro_symbols.py")
kokoro_symbols = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kokoro_symbols)
base_vocab = set(kokoro_symbols.dicts.keys())

# Revert it back so we don't accidentally ruin the user's current run state just yet
# Oh wait, we are about to overwrite it anyway, but I'll keep it as the original since we decided to revert.

missing = set()
lines_processed = 0

with open("dataset/train_list.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line: continue
        parts = line.split("|")
        if len(parts) >= 2:
            text = parts[1]
            tokens, phonemes = phonemize(text)
            flat_phonemes = [p for word in phonemes for p in word]
            for p in flat_phonemes:
                for char in p:
                    if char not in base_vocab:
                        missing.add(char)
            lines_processed += 1
            if lines_processed % 100 == 0:
                print(f"Processed {lines_processed} lines...")

print(f"Total lines processed: {lines_processed}")
print(f"Missing characters: {missing}")
