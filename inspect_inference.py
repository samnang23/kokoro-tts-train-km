import torch
from kokoro import KModel

model_path = "voices/kokoro_converted.pth"
config_path = "training/config.json"
voicepack_path = "voices/khmer.pt"

kmodel = KModel(repo_id="hexgrad/Kokoro-82M", config=config_path, model=model_path).eval()
voice = torch.load(voicepack_path, map_location="cpu", weights_only=True)

print(f"Voice shape: {voice.shape}")
text = "នេះជាការសាកល្បង"
print(f"Text length: {len(text)}")
ref_s = voice[len(text)-1]
print(f"ref_s shape: {ref_s.shape}")

output = kmodel(text, ref_s, speed=1, return_output=True)
print(f"Audio shape: {output.audio.shape}")
print(f"Audio min: {output.audio.min().item():.4f}, max: {output.audio.max().item():.4f}")
print(f"pred_dur: {output.pred_dur}")
