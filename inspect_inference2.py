import torch
from kokoro import KModel
import soundfile as sf

model_path = "voices/kokoro_converted.pth"
config_path = "training/config.json"
voicepack_path = "voices/khmer.pt"

kmodel = KModel(repo_id="hexgrad/Kokoro-82M", config=config_path, model=model_path).eval()
voice = torch.load(voicepack_path, map_location="cpu", weights_only=True)

text = "នេះជាការសាកល្បង"
ref_s = voice[len(text)-1]

output = kmodel(text, ref_s, speed=0.2, return_output=True)
print(f"Audio shape (speed=0.2): {output.audio.shape}")
print(f"pred_dur (speed=0.2): {output.pred_dur}")
sf.write('test_slow.wav', output.audio.cpu().numpy(), 24000)
