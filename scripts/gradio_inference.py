import gradio as gr
import torch
import soundfile as sf
import numpy as np
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
_kokoro_submodule = _repo_root / "kokoro"
if _kokoro_submodule.exists() and str(_kokoro_submodule) not in sys.path:
    sys.path.insert(0, str(_kokoro_submodule))

from kokoro import KModel, KPipeline

print("Loading Checkpoint and Voicepack...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = "voices/kokoro_converted.pth"
config_path = "training/config.json"
voicepack_path = "voices/khmer.pt"

kmodel = KModel(repo_id="hexgrad/Kokoro-82M", config=config_path, model=model_path)
kmodel = kmodel.to(device).eval()

# Use the new Khmer pipeline which dynamically uses khmerphonemizer
pipeline = KPipeline(lang_code="km", repo_id="hexgrad/Kokoro-82M", model=kmodel)
voice = torch.load(voicepack_path, map_location="cpu", weights_only=True)
print("Ready!")

def generate_speech(text):
    if not text.strip():
        return None
    try:
        generator = pipeline(text, voice=voice, speed=1)
        all_audio = []
        for gs, ps, audio in generator:
            all_audio.append(audio)
            
        if all_audio:
            combined = np.concatenate(all_audio)
            return (24000, combined)
        else:
            return None
    except Exception as e:
        print(f"Error during inference: {e}")
        return None

with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
    gr.Markdown("# 🎙️ Kikiri-TTS: Live Inference Testing (Stage 1)")
    gr.Markdown("> **Note:** This is testing the `first_stage.pth` model. Because Stage 2 (Prosody Predictor) has not run yet, the speed, rhythm, and emotion may be completely random! However, the core phoneme pronunciations should be correct.")
    
    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(lines=5, placeholder="Enter text to synthesize...", label="Input Text")
            submit_btn = gr.Button("Generate Speech", variant="primary")
        with gr.Column():
            audio_output = gr.Audio(label="Generated Audio", type="numpy", autoplay=True)
            
    submit_btn.click(fn=generate_speech, inputs=[text_input], outputs=[audio_output])

if __name__ == "__main__":
    demo.launch(share=True)
