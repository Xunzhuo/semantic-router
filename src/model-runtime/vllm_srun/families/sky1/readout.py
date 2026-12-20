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
import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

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


class PointHeadV2(torch.nn.Module):
    """The second point head (stage B, GUI-Actor's design; training's decision.head.PointHeadV2, ``head_v2/``): the
    marker's state and the screenshot tokens' go through one self-attention layer of the head's own, with each
    token's place in the grid added, so every patch sees its neighbours and the question before the query-key
    scores; the offset reads the head's own features."""

    def __init__(self, hidden: int, dim: int, width: int, heads: int, freqs: int):
        super().__init__()
        self.dim, self.heads, self.freqs = dim, heads, freqs
        self.inp = torch.nn.Linear(hidden, width)
        self.where = torch.nn.Linear(4 * freqs, width)
        self.norm1 = torch.nn.LayerNorm(width)
        self.qkv = torch.nn.Linear(width, 3 * width)
        self.proj = torch.nn.Linear(width, width)
        self.norm2 = torch.nn.LayerNorm(width)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(width, 4 * width),
            torch.nn.GELU(),
            torch.nn.Linear(4 * width, width),
        )
        self.norm3 = torch.nn.LayerNorm(width)
        self.q = torch.nn.Linear(width, dim, bias=False)
        self.k = torch.nn.Linear(width, dim, bias=False)
        self.off1 = torch.nn.Linear(width + dim, dim)
        self.off2 = torch.nn.Linear(dim, 2)

    def _grid(self, rows: int, cols: int, like: torch.Tensor) -> torch.Tensor:
        """Fourier features of each cell's centre, row-major: (rows * cols, 4 * freqs)."""
        y = (torch.arange(rows, device=like.device, dtype=torch.float32) + 0.5) / rows
        x = (torch.arange(cols, device=like.device, dtype=torch.float32) + 0.5) / cols
        yy, xx = (t.flatten() for t in torch.meshgrid(y, x, indexing="ij"))
        f = math.pi * 2.0 ** torch.arange(
            self.freqs, device=like.device, dtype=torch.float32
        )
        ang = torch.cat([xx[:, None] * f, yy[:, None] * f], -1)
        return torch.cat([ang.sin(), ang.cos()], -1).to(like.dtype)

    def locate(
        self, marker: torch.Tensor, image: torch.Tensor, grid: tuple[int, int]
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        """As PointHead.locate, for one marker state (H,), the image tokens' states (M, H) and their (rows, cols)."""
        rows, cols = grid
        x = self.inp(torch.cat([marker[None], image]))
        x = torch.cat([x[:1], x[1:] + self.where(self._grid(rows, cols, x))])[None]
        n, w = x.shape[1], x.shape[2]
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(1, n, 3, self.heads, w // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, n, w)
        x = x + self.proj(a)
        x = self.norm3(x + self.mlp(self.norm2(x)))[0]
        qv, keys, feats = self.q(x[0]), self.k(x[1:]), x[1:]
        probs = F.softmax((keys @ qv).float() / math.sqrt(self.dim), -1)
        best = int(probs.argmax())
        off = torch.sigmoid(
            self.off2(F.gelu(self.off1(torch.cat([feats[best], qv], -1))))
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


def bins_answer(logits: torch.Tensor, n: int, *, top: int = 3) -> dict[str, Any]:
    """A bins question's answer (point_x / point_y): the softmax over its first n codes, the best bin and the
    centre of that bin on the 0-1000 grid (the harness pairs the two axes into a point)."""
    p = F.softmax(logits[:n].float(), -1)
    order = torch.argsort(p, descending=True).tolist()
    best = order[0]
    return {
        "bin": best,
        "grid": round((best + 0.5) * GRID / n, 1),
        "p": round(float(p[best]), 6),
        "top": [[i, round(float(p[i]), 6)] for i in order[:top]],
    }


def bin_value(logits: torch.Tensor, n: int) -> int:
    """A bins question's point on the 0-1000 grid as a whole number: the centres of the best bin and its neighbours,
    weighted by their probabilities (where a point written after the same readouts lands, most of the time)."""
    p = F.softmax(logits[:n].float(), -1)
    best = int(torch.argmax(p))
    lo, hi = max(0, best - 1), min(n, best + 2)
    weights = p[lo:hi]
    centres = (torch.arange(lo, hi, device=p.device, dtype=torch.float32) + 0.5) * GRID / n
    return round(float((weights * centres).sum() / weights.sum()))


_TEXT_POINT = re.compile(r"^\s*(\d{1,4})\s*,\s*(\d{1,4})")


class TextPoint(NamedTuple):
    """A point the LM head wrote, on the 0-1000 grid, and the product of its tokens' probabilities to the line end."""

    grid_x: float
    grid_y: float
    p_joint: float


def text_point(text: str) -> tuple[float, float] | None:
    """The point the text readout wrote (" 530, 742"), on the 0-1000 grid; None when it wrote something else."""
    found = _TEXT_POINT.match(text)
    if found is None:
        return None
    x, y = int(found.group(1)), int(found.group(2))
    if x > GRID or y > GRID:
        return None
    return float(x), float(y)


def text_point_answer(value: TextPoint, size: tuple[int, int]) -> dict[str, Any]:
    """A point the LM head wrote: grid_x, grid_y as written, x, y in pixels; its confidence is the joint probability
    of the tokens it wrote (the card's second look asks again on a native crop below 0.03), and readout says where
    it came from."""
    gx, gy, joint = value
    w, h = size
    return {
        "x": round(gx / GRID * w, 1),
        "y": round(gy / GRID * h, 1),
        "grid_x": round(gx, 1),
        "grid_y": round(gy, 1),
        "confidence": round(joint, 6),
        "p_joint": round(joint, 6),
        "readout": "text",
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


def load_point_head_v2(
    tensors: Mapping[str, torch.Tensor], hidden: int, config: Mapping[str, Any]
) -> PointHeadV2:
    head = PointHeadV2(
        hidden,
        int(config["dim"]),
        int(config["width"]),
        int(config["heads"]),
        int(config["freqs"]),
    )
    missing, unexpected = head.load_state_dict(dict(tensors), strict=False)
    if missing or unexpected:
        raise ValueError(f"head_v2 tensors: missing {missing}, unexpected {unexpected}")
    return head.eval()
