"""
Islamic Moral Story Chatbot — GPT-2 powered
=============================================

A simple terminal chatbot: you type a moral value keyword
(e.g. "honesty", "patience", "sabr", "tawadu", "gratitude", "kindness",
or any other word you like), and it generates a short Islamic-themed
moral story for children conditioned on that value, using GPT-2.

This is the same generation logic from the research notebook, just
wrapped in an interactive loop instead of a batch run — meant to be
run locally in VS Code / a terminal rather than in Google Colab.

----------------------------------------------------------------------
SETUP (run once in your terminal, inside your project folder):

    python -m venv venv
    venv\\Scripts\\activate          (Windows)
    source venv/bin/activate        (macOS/Linux)

    pip install transformers torch pandas

Then run this file:

    python islamic_story_chatbot.py

----------------------------------------------------------------------
⚠️ Research/content note:
GPT-2 has no grounding in Islamic sources. It can produce theologically
imprecise or generic content. Treat every generated story as a draft
that needs review by someone with Islamic knowledge before it's used
with real children or saved as research/dataset material.
----------------------------------------------------------------------
"""

import os
import re
import csv
import textwrap
from datetime import datetime

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, set_seed


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

MODEL_NAME = "gpt2-medium"   # use "gpt2" for a smaller/faster model
OUTPUT_DIR = "islamic_stories_output"
LOG_CSV = os.path.join(OUTPUT_DIR, "chat_history.csv")

# Hand-written opening hooks for known moral values, used to anchor the
# story's setting and prevent GPT-2 from drifting off-topic. Unknown
# keywords fall back to a generic hook built from the keyword itself.
MORAL_VALUE_HOOKS = {
    "honesty": "Once, in a small village near the mosque, there lived a young boy named Yusuf who always told the truth, even when it was hard.",
    "patience": "In a quiet town, there lived a girl named Maryam who was learning the meaning of sabr, patience, during the hardest days of her life.",
    "gratitude": "Under the date palm trees, an old man named Ibrahim taught his grandchildren about shukr, being grateful to Allah for every blessing.",
    "kindness": "Near the marketplace of a small town, a boy named Bilal was known by everyone for his kindness to strangers and animals alike.",
    "sabr": "When the drought came to their village, Aisha's family had to learn the true meaning of sabr, patient endurance through hardship.",
    "tawadu": "Although he was the richest merchant in the city, Khalid always remembered the importance of tawadu, humility, in everything he did.",
}

ISLAMIC_MARKERS = [
    "allah", "insha'allah", "inshallah", "alhamdulillah", "mosque", "masjid",
    "prophet", "muhammad", "quran", "qur'an", "eid", "ramadan", "sabr",
    "shukr", "salam", "muslim", "imam", "dua", "jannah", "tawadu",
]

LESSON_MARKERS = [
    "learned", "lesson", "realized", "understood", "from that day",
    "taught", "remember", "important", "must always", "should always",
]


# ----------------------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------------------

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("⚠️  No GPU detected — generation will be slower on CPU, "
              "but it will still work.")

    print(f"Loading tokenizer and model: {MODEL_NAME} ... "
          f"(first run downloads ~1.5GB, may take a minute)")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    tokenizer.pad_token = tokenizer.eos_token

    print("✅ Model loaded. Ready to chat.\n")
    return tokenizer, model, device


# ----------------------------------------------------------------------
# PROMPT TEMPLATE
# ----------------------------------------------------------------------

def build_prompt(moral_value: str) -> str:
    """
    Builds a conditioning prompt for GPT-2 given a moral value keyword.
    """
    moral_value_clean = moral_value.strip().lower()
    hook = MORAL_VALUE_HOOKS.get(
        moral_value_clean,
        f"In a small Muslim village, there once lived a child who learned "
        f"a powerful lesson about {moral_value_clean}."
    )

    prompt = (
        f"Title: A Short Islamic Story for Children About {moral_value.title()}\n\n"
        f"This is a gentle, simple moral story for young children, set in a "
        f"Muslim community, that teaches the value of {moral_value_clean}. "
        f"The story is warm, easy to understand, and ends with a clear lesson.\n\n"
        f"Story:\n{hook}"
    )
    return prompt


# ----------------------------------------------------------------------
# GENERATION
# ----------------------------------------------------------------------

def generate_story(tokenizer, model, device, moral_value: str,
                    max_new_tokens: int = 220,
                    temperature: float = 0.8,
                    top_k: int = 50,
                    top_p: float = 0.92,
                    repetition_penalty: float = 1.3,
                    no_repeat_ngram_size: int = 3,
                    seed: int = None) -> str:
    if seed is not None:
        set_seed(seed)

    prompt = build_prompt(moral_value)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return full_text


# ----------------------------------------------------------------------
# HEURISTIC SCORING (same placeholder logic as the notebook)
# ----------------------------------------------------------------------

def score_fluency(text: str) -> float:
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) < 2:
        return 4.0
    lengths = [len(s.split()) for s in sentences]
    avg_len = sum(lengths) / len(lengths)
    variety = len(set(lengths)) / len(lengths)
    words = text.lower().split()
    repetition_ratio = 1 - (len(set(words)) / max(len(words), 1))
    score = 10 * (0.5 * min(avg_len / 15, 1) + 0.3 * variety + 0.2 * (1 - repetition_ratio))
    return round(min(max(score, 0), 10), 1)


def score_moral_clarity(text: str, moral_value: str) -> float:
    text_lower = text.lower()
    lesson_hits = sum(1 for m in LESSON_MARKERS if m in text_lower)
    value_hits = 1 if moral_value.lower() in text_lower else 0
    score = min(lesson_hits, 4) * 1.5 + value_hits * 4
    return round(min(max(score, 0), 10), 1)


def score_cultural_relevance(text: str) -> float:
    text_lower = text.lower()
    hits = sum(1 for m in ISLAMIC_MARKERS if m in text_lower)
    score = min(hits, 6) * 1.6
    return round(min(max(score, 0), 10), 1)


# ----------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------

def log_to_csv(row: dict):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_exists = os.path.isfile(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ----------------------------------------------------------------------
# CHAT LOOP
# ----------------------------------------------------------------------

def main():
    print("=" * 70)
    print("📖  Islamic Moral Story Chatbot (GPT-2)")
    print("=" * 70)
    print("Type a moral value (e.g. honesty, patience, gratitude, kindness,")
    print("sabr, tawadu — or any other value you like) to generate a story.")
    print("Type 'quit' or 'exit' to stop.\n")

    tokenizer, model, device = load_model()

    while True:
        user_input = input("Enter a moral value > ").strip()

        if not user_input:
            print("Please type a moral value, or 'quit' to exit.\n")
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye! 👋")
            break

        print(f"\nGenerating a story about '{user_input}' ...\n")
        story = generate_story(tokenizer, model, device, user_input)

        print("-" * 70)
        print(textwrap.fill(story, width=90))
        print("-" * 70)

        fluency = score_fluency(story)
        clarity = score_moral_clarity(story, user_input)
        relevance = score_cultural_relevance(story)
        average = round((fluency + clarity + relevance) / 3, 2)

        print(f"\n[Heuristic scores — placeholder only, not validated metrics]")
        print(f"  Fluency:            {fluency}/10")
        print(f"  Moral clarity:      {clarity}/10")
        print(f"  Cultural relevance: {relevance}/10")
        print(f"  Average:            {average}/10\n")

        log_to_csv({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "moral_value": user_input,
            "story": story,
            "fluency_score": fluency,
            "moral_clarity_score": clarity,
            "cultural_relevance_score": relevance,
            "average_score": average,
        })
        print(f"(Saved to {LOG_CSV})\n")


if __name__ == "__main__":
    main()
