#!/usr/bin/env python3
import json
import os
from pathlib import Path
from khmerphonemizer import phonemize

def main():
    dataset_dir = Path("dataset")
    training_dir = Path("training")
    training_dir.mkdir(parents=True, exist_ok=True)
    
    # Check audio symlink
    audio_dir = dataset_dir / "audio"
    if not audio_dir.exists():
        os.symlink("wavs", audio_dir, target_is_directory=True)
        print("Created symlink dataset/audio -> wavs")

    # Read config.json just to verify it exists
    config_path = training_dir / "config.json"
    if not config_path.exists():
        print(f"Error: {config_path} not found. Did you run 'python scripts/prepare_training.py convert-weights'?")
        return

    # Read texts and find unique chars
    train_in = dataset_dir / "train_list.txt"
    val_in = dataset_dir / "val_list.txt"
    
    train_lines = []
    val_lines = []
    
    # Mapping rare Khmer IPA symbols to Kokoro's English IPA equivalents
    MAPPING = {
        'ŭ': 'u',
        'ɗ': 'd',
        'ɓ': 'b',
        'ĕ': 'e',
        'ŏ': 'o'
    }
    
    def process_file(in_path, out_lines):
        if not in_path.exists():
            return
        count = 0
        with open(in_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split("|", 1)
                if len(parts) == 2:
                    wav_path, text = parts
                    filename = wav_path.replace("wavs/", "")
                    
                    # Convert Khmer text to IPA phonemes
                    tokens, phonemes = phonemize(text)
                    ps = "".join(char for word in phonemes for char in word)
                    
                    # Apply mapping
                    for k, v in MAPPING.items():
                        ps = ps.replace(k, v)
                    
                    # Write to training list with the IPA representation and speaker_id 0
                    out_lines.append(f"{filename}|{ps}|0\n")
                    count += 1
        print(f"Processed {count} entries from {in_path}")

    print("Converting dataset to IPA...")
    process_file(train_in, train_lines)
    process_file(val_in, val_lines)
    
    # Write train and val lists
    train_out = training_dir / "train_list.txt"
    val_out = training_dir / "val_list.txt"
    
    with open(train_out, "w", encoding="utf-8") as f:
        f.writelines(train_lines)
    with open(val_out, "w", encoding="utf-8") as f:
        f.writelines(val_lines)
        
    print(f"Wrote {train_out} ({len(train_lines)} entries)")
    print(f"Wrote {val_out} ({len(val_lines)} entries)")
    print("Done! The dataset is now correctly formatted with IPA phonemes.")

if __name__ == "__main__":
    main()
