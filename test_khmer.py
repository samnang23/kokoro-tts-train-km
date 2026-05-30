import sys
sys.path.insert(0, "kokoro")
from kokoro import KPipeline
pipeline = KPipeline(lang_code="d", model=False)
result = list(pipeline("នេះជាការសាកល្បង"))
print(result)
