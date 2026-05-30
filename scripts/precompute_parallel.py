#!/usr/bin/env python3
import sys
import os
from pathlib import Path
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np
import torch
import torchaudio
import librosa

DATASET_DIR = Path("./dataset")
TRAINING_DIR = Path("./training")
WAVS_DIR = DATASET_DIR / "audio"
TRAIN_LIST = TRAINING_DIR / "train_list.txt"
VAL_LIST = TRAINING_DIR / "val_list.txt"
MELS_DIR = TRAINING_DIR / "mels"
F0_DIR = TRAINING_DIR / "f0"

SAMPLE_RATE = 24000
N_FFT = 2048
HOP_LENGTH = 300
WIN_LENGTH = 1200
N_MELS = 80
F_MIN = 0
F_MAX = 8000

def process_file(filename):
    wav_path = WAVS_DIR / filename
    mel_path = MELS_DIR / (filename.replace("/", "_").replace(".wav", ".npy"))
    f0_path = F0_DIR / (filename.replace("/", "_").replace(".wav", ".npy"))

    if mel_path.exists() and f0_path.exists():
        return "skipped"

    try:
        waveform, sr = torchaudio.load(str(wav_path))
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=F_MIN,
            f_max=F_MAX,
            power=1.0,
            normalized=False,
        )
        mel = mel_transform(waveform)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        np.save(str(mel_path), mel.squeeze(0).numpy())

        y = waveform.squeeze().numpy()
        f0, _, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
        )
        f0 = np.nan_to_num(f0, nan=0.0)
        np.save(str(f0_path), f0)

        return "computed"
    except Exception as e:
        print(f"ERROR {filename}: {e}")
        return "error"

def main():
    MELS_DIR.mkdir(parents=True, exist_ok=True)
    F0_DIR.mkdir(parents=True, exist_ok=True)

    wav_files = set()
    for list_file in [TRAIN_LIST, VAL_LIST]:
        if not list_file.exists():
            print(f"ERROR: {list_file} not found.")
            sys.exit(1)
        with open(list_file) as f:
            for line in f:
                filename = line.strip().split("|")[0]
                wav_files.add(filename)

    wav_files = sorted(list(wav_files))
    print(f"Pre-computing features for {len(wav_files):,} files using {multiprocessing.cpu_count()} cores...")

    computed = 0
    skipped = 0
    errors = 0

    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        futures = {executor.submit(process_file, f): f for f in wav_files}
        for future in tqdm(as_completed(futures), total=len(wav_files), desuc="Parallel Features"):
            res = future.result()
            if res == "computed":
                computed += 1
            elif res == "skipped":
                skipped += 1
            else:
                errors += 1

    print(f"\nComputed: {computed}  Skipped: {skipped}  Errors: {errors}")

if __name__ == "__main__":
    main()
