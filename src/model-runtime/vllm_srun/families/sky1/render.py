"""A Sky-1 request as the model reads it, exactly as training rendered it: the system
turn, the user turn (the screenshot, then a crop and an audio clip when the request has them, then the state and
every question with its options under answer codes), the chat template's generation prompt and one answer marker
per question. A marker's colon is its own token; its position is where the question is read.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .schema import BINS, POINT, Question

QUESTIONS_SPLIT = "\n\nQuestions:\n"  # where a text_first layout puts the screenshot


def user_text(state: str, questions: Sequence[Question], codes: Sequence[str]) -> str:
    blocks = []
    for q in questions:
        lines = [f"{q.name}: {q.instructions}"]
        if q.type not in (
            POINT,
            BINS,
        ):  # a bins question names its codes in its instructions
            for code, key, desc in zip(codes, q.options, q.descriptions, strict=False):
                lines.append(f"{code}: {key}" + (f" - {desc}" if desc else ""))
        blocks.append("\n".join(lines))
    return (
        "State:\n"
        + state
        + "\n\nQuestions:\n"
        + "\n\n".join(blocks)
        + "\n\nAnswer each question on its own line: its name, then its answer."
    )


def markers(questions: Sequence[Question]) -> str:
    return "\n".join(f"{q.name}:" for q in questions)


def messages(
    system: str,
    state: str,
    questions: Sequence[Question],
    codes: Sequence[str],
    *,
    crop: bool,
    audio: bool,
    text_first: bool = False,
) -> list[dict[str, Any]]:
    media: list[dict[str, Any]] = [{"type": "image"}]
    if crop:
        media.append({"type": "image"})
    if audio:
        media.append({"type": "audio"})
    text = user_text(state, questions, codes)
    if text_first:  # training's decision/render.py messages(text_first=True)
        head, tail = text.split(QUESTIONS_SPLIT, 1)
        content = [
            {"type": "text", "text": head},
            *media,
            {"type": "text", "text": "Questions:\n" + tail},
        ]
    else:
        content = [*media, {"type": "text", "text": text}]
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]
