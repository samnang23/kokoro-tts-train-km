#!/usr/bin/env python3
import json
import os
from pathlib import Path

def main():
    dataset_dir = Path("dataset")
    training_dir = Path("training")
    training_dir.mkdir(parents=True, exist_ok=True)
    
    # Check audio symlink
    audio_dir = dataset_dir / "audio"
    if not audio_dir.exists():
        os.symlink("wavs", audio_dir, target_is_directory=True)
        print("Created symlink dataset/audio -> wavs")

    # Read config.json
    config_path = training_dir / "config.json"
    if not config_path.exists():
        print(f"Error: {config_path} not found. Did you run 'python scripts/prepare_training.py convert-weights'?")
        return

    with open(config_path) as f:
        config = json.load(f)

    vocab = config["vocab"]
    
    # Read texts and find unique chars
    train_in = dataset_dir / "train_list.txt"
    val_in = dataset_dir / "val_list.txt"
    
    all_chars = set()
    train_lines = []
    val_lines = []
    
    def process_file(in_path, out_lines):
        if not in_path.exists():
            return
        with open(in_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split("|", 1)
                if len(parts) == 2:
                    wav_path, text = parts
                    # We only want the basename if we symlinked dataset/audio to dataset/wavs.
                    # WAVS_DIR is dataset/audio. 
                    # By stripping 'wavs/', filename="1211.wav". 
                    # Then WAVS_DIR / filename -> dataset/audio/1211.wav -> valid.
                    filename = wav_path.replace("wavs/", "")
                    all_chars.update(text)
                    out_lines.append(f"{filename}|{text}|df_khmer\n")

    process_file(train_in, train_lines)
    process_file(val_in, val_lines)
    
    print(f"Found {len(all_chars)} unique characters in the dataset.")
    
    # Map new characters into unused slots
    used_ids = set(vocab.values())
    used_ids.add(0) # pad
    unused_ids = [i for i in range(1, 178) if i not in used_ids]
    
    new_chars = [c for c in sorted(all_chars) if c not in vocab]
    print(f"{len(new_chars)} characters are not in the current vocab.")
    
    # If not enough unused slots, we can overwrite some IPA symbols
    # that are not used in our dataset.
    if len(new_chars) > len(unused_ids):
        shortage = len(new_chars) - len(unused_ids)
        print(f"Short of {shortage} slots. Overwriting unused IPA symbols from vocab...")
        # Find characters in vocab that are NOT in all_chars, and not basic punctuation
        basic_punct = set(";:,.!?-—…\"()“” ")
        candidates_to_remove = [c for c in vocab if c not in all_chars and c not in basic_punct]
        
        for _ in range(shortage):
            if not candidates_to_remove:
                print("Error: Could not find enough symbols to remove!")
                return
            c_to_remove = candidates_to_remove.pop(0)
            freed_id = vocab.pop(c_to_remove)
            unused_ids.append(freed_id)
            print(f"Freed ID {freed_id} (was {repr(c_to_remove)})")
            
    for ch in new_chars:
        slot = unused_ids.pop(0)
        vocab[ch] = slot
        print(f"Mapped {repr(ch)} to ID {slot}")
        
    # Write updated config
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"\nUpdated {config_path} with new vocabulary.")
    
    # Write train and val lists
    train_out = training_dir / "train_list.txt"
    val_out = training_dir / "val_list.txt"
    
    with open(train_out, "w", encoding="utf-8") as f:
        f.writelines(train_lines)
    with open(val_out, "w", encoding="utf-8") as f:
        f.writelines(val_lines)
        
    print(f"Wrote {train_out} ({len(train_lines)} entries)")
    print(f"Wrote {val_out} ({len(val_lines)} entries)")

if __name__ == "__main__":
    main()
