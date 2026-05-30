import sys
from khmerphonemizer import phonemize
import importlib.util

spec = importlib.util.spec_from_file_location("kokoro_symbols", "StyleTTS2/kokoro_symbols.py")
kokoro_symbols = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kokoro_symbols)

text = "នេះជាការសាកល្បង"
tokens, phonemes = phonemize(text)
flat_phonemes = [p for word in phonemes for p in word]

print(f"Flat phonemes: {flat_phonemes}")

missing = set()
for p in flat_phonemes:
    if p not in kokoro_symbols.dicts:
        # Check if single characters of the phoneme string are missing (some G2Ps output multichar phonemes)
        for char in p:
            if char not in kokoro_symbols.dicts:
                missing.add(char)
        
print(f"Missing from Kokoro vocab: {missing}")
