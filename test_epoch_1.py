import sys
import torch
import soundfile as sf
import numpy as np

sys.path.insert(0, 'kokoro')
from kokoro import KModel, KPipeline

model_path = 'voices/kokoro_converted_epoch9.pth'
config_path = 'training/config.json'
voicepack_path = 'voices/khmer_epoch9.pt'

print("Loading model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
kmodel = KModel(repo_id='hexgrad/Kokoro-82M', config=config_path, model=model_path).eval().to(device)

print("Loading pipeline...")
pipeline = KPipeline(lang_code='km', repo_id='hexgrad/Kokoro-82M', model=kmodel)

print("Loading voicepack...")
voice = torch.load(voicepack_path, map_location='cpu', weights_only=True)

text = "មិត្តហ្វូនមានគម្រោងនិយាយធូរថ្លៃជាងគេហើយសេវាខ្លាំងទៀតផង"
print(f"Generating audio for text: {text}")

generator = pipeline(text, voice=voice, speed=1)
audio_list = []
for gs, ps, audio in generator:
    print(f"Phonemes: {ps}")
    audio_list.append(audio)

if audio_list:
    combined = np.concatenate(audio_list)
    sf.write('epoch_9_test.wav', combined, 24000)
    print("Saved epoch_9_test.wav successfully!")
else:
    print("No audio generated.")
