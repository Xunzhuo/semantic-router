"""Sky-1's answers from the backbone's final hidden states, as training reads them.

A choice, noul or score question: the FP32 code readout (the output rows of the 255 answer codes) at the
question's marker, softmaxed over its first n codes. A point question: the marker's state through the point
head's query, every image token of the screenshot (or of the crop) through its key; their scaled dot products
softmaxed over the image are the patch probabilities. A small MLP on the best patch's token and the query gives
the offset (dx, dy) in [0, 1) from that patch's top-left corner; the point is that corner plus the offset times
the patch size, with the patch's probability as its confidence.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from .schema import Question

GRID = 1000


class PointHead(torch.nn.Module):
    """The trained point head (``point_head.safetensors``: q, k, off1, off2)."""

    def __init__(self, hidden: int, dim: int):
        super().__init__()
        self.dim = dim
        self.q = torch.nn.Linear(hidden, dim, bias=False)
        self.k = torch.nn.Linear(hidden, dim, bias=False)
        self.off1 = torch.nn.Linear(hidden + dim, dim)
        self.off2 = torch.nn.Linear(dim, 2)

    def locate(
        self, marker: torch.Tensor, image: torch.Tensor
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        """(patch probabilities over the image tokens, the best one, its offset in [0, 1)) for one marker state
        (H,) and the image tokens' states (M, H)."""
        q = self.q(marker)
        probs = F.softmax((self.k(image) @ q).float() / math.sqrt(self.dim), -1)
        best = int(probs.argmax())
        off = torch.sigmoid(
            self.off2(F.gelu(self.off1(torch.cat([image[best], q], -1))))
        ).float()
        return probs, best, off


def code_answer(
    logits: torch.Tensor,
    question: Question,
    codes: Sequence[str],
    *,
    temperature: float = 1.0,
    top: int = 3,
) -> dict[str, Any]:
    """A code question's answer from the readout's logits over the 255 codes at its marker."""
    n = len(question.options)
    p = F.softmax(logits[:n].float() / temperature, -1)
    order = torch.argsort(p, descending=True).tolist()
    best = order[0]
    return {
        "code": codes[best],
        "key": question.options[best],
        "p": round(float(p[best]), 6),
        "top": [[question.options[i], round(float(p[i]), 6)] for i in order[:top]],
    }


def point_answer(
    probs: torch.Tensor,
    best: int,
    offset: torch.Tensor,
    grid: tuple[int, int],
    size: tuple[int, int],
) -> dict[str, Any]:
    """A point from the best patch and its offset: ``grid`` is the image tokens' (rows, columns) in reading order,
    ``size`` the screenshot's (width, height) in pixels; x, y in pixels and grid_x, grid_y on the 0-1000 grid."""
    rows, cols = grid
    if probs.numel() != rows * cols:
        raise ValueError(f"{probs.numel()} image tokens for a {rows}x{cols} grid")
    row, col = divmod(best, cols)
    fx = (col + float(offset[0])) / cols
    fy = (row + float(offset[1])) / rows
    w, h = size
    return {
        "x": round(fx * w, 1),
        "y": round(fy * h, 1),
        "grid_x": round(fx * GRID, 1),
        "grid_y": round(fy * GRID, 1),
        "confidence": round(float(probs[best]), 6),
    }


def load_point_head(
    tensors: Mapping[str, torch.Tensor], hidden: int, dim: int
) -> PointHead:
    head = PointHead(hidden, dim)
    missing, unexpected = head.load_state_dict(dict(tensors), strict=False)
    if missing or unexpected:
        raise ValueError(
            f"point head tensors: missing {missing}, unexpected {unexpected}"
        )
    return head.eval()
