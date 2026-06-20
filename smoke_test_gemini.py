"""Smoke test: verify Concordia works with Gemini + a local embedder.

Usage:
    export GEMINI_API_KEY=...        # from https://aistudio.google.com/apikey
    ./venv/bin/python smoke_test_gemini.py
"""

import os

import numpy as np
import sentence_transformers

from concordia.contrib.language_models.google import gemini_model
from concordia.document import interactive_document

MODEL_NAME = "gemini-2.5-flash"  # fast + cheap; swap for gemini-2.5-pro if desired


def main() -> None:
  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key:
    raise SystemExit("Set GEMINI_API_KEY first (https://aistudio.google.com/apikey)")

  # 1) Language model
  model = gemini_model.GeminiModel(model_name=MODEL_NAME, api_key=api_key)
  text = model.sample_text(
      "Question: What is the capital of France?\nAnswer: The capital of France is ",
      max_tokens=256,
  )
  print(f"[LLM] sample_text -> {text!r}")

  # Multiple choice via the same path Concordia uses internally.
  doc = interactive_document.InteractiveDocument(model)
  idx = doc.multiple_choice_question(
      "What color is the sky on a clear day?",
      answers=["green", "blue", "purple"],
  )
  print(f"[LLM] multiple_choice_question -> idx={idx} ({['green','blue','purple'][idx]!r})")

  # 2) Embedder (associative memory)
  st = sentence_transformers.SentenceTransformer(
      "sentence-transformers/all-mpnet-base-v2"
  )
  embedder = lambda x: st.encode(x, show_progress_bar=False)
  vec = embedder("hello world")
  print(f"[EMB] embedding dim -> {np.asarray(vec).shape}")

  print("\nSUCCESS: Gemini + embedder are wired up correctly.")


if __name__ == "__main__":
  main()
