"""
Islamic Moral Story Chatbot — Gradio ChatInterface frontend
"""

import io
import os
import sys
import warnings
from contextlib import redirect_stdout
from datetime import datetime

import gradio as gr

from islamic_story_chatbot import (
    MORAL_VALUE_HOOKS,
    generate_story as generate_story_text,
    load_model,
    log_to_csv,
    score_cultural_relevance,
    score_fluency,
    score_moral_clarity,
)

EXAMPLES = [value.title() for value in MORAL_VALUE_HOOKS.keys()]


def _load_model_quietly():
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        return load_model()


print("Loading GPT-2 model (first run may download ~1.5GB)...", file=sys.stderr)
TOKENIZER, MODEL, DEVICE = _load_model_quietly()
print("Model ready.", file=sys.stderr)


def generate_story(message, history):
    """
    message = user input (moral value)
    history = chat history (auto-managed by Gradio)
    """
    if not message or not message.strip():
        return "Please enter a moral value (e.g. honesty, patience, gratitude)."

    value = message.strip()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        story = generate_story_text(TOKENIZER, MODEL, DEVICE, value)

    fluency = score_fluency(story)
    clarity = score_moral_clarity(story, value)
    relevance = score_cultural_relevance(story)
    average = round((fluency + clarity + relevance) / 3, 2)

    log_to_csv(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "moral_value": value,
            "story": story,
            "fluency_score": fluency,
            "moral_clarity_score": clarity,
            "cultural_relevance_score": relevance,
            "average_score": average,
        }
    )

    scores = (
        f"\n\n---\n"
        f"**Story Scores** *(heuristic placeholders, not validated metrics)*\n\n"
        f"- Fluency Score: **{fluency}/10**\n"
        f"- Moral Clarity Score: **{clarity}/10**\n"
        f"- Cultural Relevance Score: **{relevance}/10**\n"
        f"- Average Score: **{average}/10**"
    )

    return story + scores


demo = gr.ChatInterface(
    fn=generate_story,
    title="🕌 Islamic Moral Story Chatbot",
    description=(
        "Enter a moral value like honesty, patience, kindness, sabr, or tawadu "
        "and get an Islamic moral story generated with GPT-2."
    ),
    examples=EXAMPLES,
    show_progress="full",
)


if __name__ == "__main__":
    if sys.platform == "win32":
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")
        os.environ.setdefault("PYTHONUTF8", "1")

    demo.launch(
        theme=gr.themes.Soft(),
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )
