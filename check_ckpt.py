import torch
import glob
ckpt_paths = glob.glob("logs/kokoro-deutsch/*.pth")
print(f"Checkpoints found: {ckpt_paths}")
for p in ckpt_paths:
    try:
        c = torch.load(p, map_location="cpu", weights_only=False)
        print(f"{p}: epoch {c.get('epoch', 'unknown')}")
    except Exception as e:
        print(f"{p}: error {e}")
