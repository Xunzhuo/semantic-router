"""Greedy decoding of a Qwen3.5 backbone, as Transformers 5.17 ``generate`` runs it.

The prefill runs the chunked gated delta rule and keeps its final state, the last
convolution frames (left-padded with zeros when the prompt is shorter) and every
attention key and value, padding included. Positions are the attention mask's
cumsum, and a padding position is 0; the logit is the last position's, so a
shorter row is read at its padding. Each new token takes the position one past
that row's last one (``generate`` appends it; it does not recompute the cumsum)
and runs ``causal_conv1d_update`` and the recurrent gated delta rule. It attends
to the cached keys with the prompt's padding masked out, and with no mask when
the batch has none. The LM head runs in the weight's dtype and the arg-max in FP32.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F

from .common import causal_mask
from .qwen3_5 import Qwen3_5Backbone, Qwen3_5Layer

LayerState = tuple[torch.Tensor, torch.Tensor]
# A draft token checked by one forward is trusted only when its arg-max leads by this many logits: closer calls are
# where one forward over several tokens and today's one-token steps may round apart, so the steps decide them.
SPEC_MARGIN = 0.5


def rotary_positions(attention_mask: torch.Tensor) -> torch.Tensor:
    """Text rotary positions ``[3, batch, length]``: the mask's cumsum, padding at 0.

    The same index on every section. This is ``_prepare_position_ids_for_generation``
    with an attention mask (padding would otherwise be position -1).
    """
    positions = attention_mask.long().cumsum(dim=-1) - 1
    positions = positions.masked_fill(attention_mask == 0, 0)
    return positions.unsqueeze(0).expand(3, -1, -1)


def linear_padding(mask: torch.Tensor) -> torch.Tensor | None:
    """The prefill's linear-attention mask: none for one token or an unpadded batch."""
    if mask.shape[1] == 1 or bool(torch.all(mask == 1)):
        return None
    return mask


def decode_mask(attention_mask: torch.Tensor) -> torch.Tensor | None:
    """The one-query mask ``[batch, 1, 1, keys]``: keep the real keys, or none when nothing is padding.

    A generated token is never padding, so this only drops the prompt's right-padding.
    One query is not causal; the mask is the whole key side.
    """
    if bool(torch.all(attention_mask == 1)):
        return None
    return attention_mask.to(dtype=torch.bool)[:, None, None, :]


def _layers(
    backbone: Qwen3_5Backbone,
    hidden: torch.Tensor,
    rotary: tuple[torch.Tensor, torch.Tensor],
    full_mask: torch.Tensor | None,
    linear_mask: torch.Tensor | None,
    past: list[LayerState] | None,
) -> tuple[torch.Tensor, list[LayerState]]:
    assert backbone.kernels is not None, "bind kernels before running the backbone"
    states: list[LayerState] = []
    for index, layer in enumerate(backbone.layers):
        hidden, state = cast(Qwen3_5Layer, layer).forward_cached(
            hidden,
            rotary,
            full_mask,
            linear_mask,
            backbone.kernels,
            None if past is None else past[index],
        )
        states.append(state)
    return backbone.norm(hidden), states


def prefill(
    backbone: Qwen3_5Backbone, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> tuple[torch.Tensor, list[LayerState]]:
    """Final-norm hidden states of a right-padded causal prompt, and each layer's cache."""
    hidden = backbone.embed_tokens(input_ids)
    length = hidden.shape[1]
    rotary = backbone.rotary_emb(hidden, rotary_positions(attention_mask))
    full = causal_mask(attention_mask, length)
    return _layers(backbone, hidden, rotary, full, linear_padding(attention_mask), None)


def step(
    backbone: Qwen3_5Backbone,
    token_ids: torch.Tensor,
    past: list[LayerState],
    positions: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[LayerState]]:
    """One new token per row at ``positions`` ``[batch]``, from ``past``.

    ``attention_mask`` covers the cached keys and this token. Padding keys are masked.
    """
    hidden = backbone.embed_tokens(token_ids[:, None])
    rotary = backbone.rotary_emb(hidden, positions.view(1, -1, 1).expand(3, -1, 1))
    return _layers(backbone, hidden, rotary, decode_mask(attention_mask), None, past)


def pad_batch(
    rows: Sequence[Sequence[int]], pad_token_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad ``rows`` with ``pad_token_id``. The mask is 1 on real tokens."""
    if not rows or any(len(row) == 0 for row in rows):
        raise ValueError("generation needs one or more non-empty token rows")
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        ids[index, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        mask[index, : len(row)] = 1
    return ids, mask


def logits_of(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The LM head on the last position, in the weight's dtype, as FP32 logits ``[batch, vocab]``."""
    last = hidden[:, -1].to(weight.dtype)
    return F.linear(last, weight).float()


def greedy(
    backbone: Qwen3_5Backbone,
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int,
) -> list[list[int]]:
    """Greedy new tokens for each row, not including ``eos_token_id``.

    A row that has already finished is fed ``pad_token_id``; the row that just
    emitted the end token is fed that token for one step, as ``generate`` does.
    """
    if max_new_tokens < 1:
        return [[] for _ in range(input_ids.shape[0])]
    positions = rotary_positions(attention_mask)[0]
    hidden, past = prefill(backbone, input_ids, attention_mask)
    # The next position is one past the last one, per row. A right-padded row's last
    # position is 0, so its first new token is position 1.
    cursor = positions[:, -1] + 1
    return _decode(
        backbone,
        weight,
        hidden,
        past,
        cursor,
        attention_mask,
        max_new_tokens,
        eos_token_id,
        pad_token_id,
    )


def greedy_embeds(
    backbone: Qwen3_5Backbone,
    weight: torch.Tensor,
    embeds: torch.Tensor,
    positions: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int,
    probs: list[list[float]] | None = None,
    gather: torch.Tensor | None = None,
    gathered: list[torch.Tensor] | None = None,
) -> list[list[int]]:
    """Greedy new tokens after unpadded prompts given as embeddings ``[B, L, hidden]`` (image features in place,
    ``Qwen3_5Backbone.embed``) with their rotary ``positions`` ``[3, B, L]`` (``rope_index``). The new tokens are
    text: each takes the position one past the prompt's largest, on every axis, as after any image.

    With ``gather`` ``[B, G]``, the prompt's final-norm hidden states at those positions are appended to
    ``gathered`` as one ``[B, G, hidden]`` tensor: readouts of the same prefill the tokens are decoded from."""
    if gather is not None and gathered is None:
        raise ValueError("gather needs a gathered list to append to")
    batch, length = embeds.shape[:2]
    if max_new_tokens < 1 and gather is None:
        return [[] for _ in range(batch)]
    mask = torch.ones((batch, length), dtype=torch.long, device=embeds.device)
    rotary = backbone.rotary_emb(embeds, positions)
    hidden, past = _layers(
        backbone, embeds, rotary, causal_mask(mask, length), None, None
    )
    if gather is not None and gathered is not None:
        rows = torch.arange(batch, device=hidden.device)
        gathered.append(hidden[rows[:, None], gather.to(hidden.device)])
    if max_new_tokens < 1:
        return [[] for _ in range(batch)]
    cursor = positions.amax(dim=(0, 2)) + 1
    return _decode(
        backbone,
        weight,
        hidden,
        past,
        cursor,
        mask,
        max_new_tokens,
        eos_token_id,
        pad_token_id,
        probs=probs,
    )


def _decode(
    backbone: Qwen3_5Backbone,
    weight: torch.Tensor,
    hidden: torch.Tensor,
    past: list[LayerState],
    cursor: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int,
    probs: list[list[float]] | None = None,
) -> list[list[int]]:
    """The greedy loop after a prefill: ``hidden``'s last position gives the first token. With ``probs`` (one list
    per row), each chosen token's probability is appended to its row (the end token's is not)."""
    mask = attention_mask
    done = [False] * hidden.shape[0]
    chosen: list[list[int]] = [[] for _ in done]
    for step_index in range(max_new_tokens):
        logits = logits_of(hidden, weight)
        tokens = torch.argmax(logits, dim=-1)
        picked = (
            torch.softmax(logits.float(), dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1).tolist()
            if probs is not None
            else None
        )
        already = list(done)
        for index, token in enumerate(tokens.tolist()):
            if done[index]:
                continue
            if eos_token_id is not None and token == eos_token_id:
                done[index] = True
            else:
                chosen[index].append(token)
                if probs is not None and picked is not None:
                    probs[index].append(float(picked[index]))
        if all(done) or step_index == max_new_tokens - 1:
            break
        feed = tokens.clone()
        for index, flag in enumerate(already):
            if flag:
                feed[index] = pad_token_id
        mask = torch.cat(
            [
                mask,
                torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=mask.device),
            ],
            dim=1,
        )
        hidden, past = step(backbone, feed, past, cursor, mask)
        cursor = cursor + 1
    return chosen



def extend(
    backbone: Qwen3_5Backbone,
    token_ids: torch.Tensor,
    past: list[LayerState],
    cached: int,
    start: int,
) -> torch.Tensor:
    """The final-norm hidden states ``[1, k, hidden]`` of ``token_ids`` ``[1, k]`` after a cached unpadded prompt of
    ``cached`` tokens whose next text position is ``start``. Each token attends to the whole prompt and to the tokens
    before it. The cache passed in is left as it was, so drafts can be checked again from the same prompt."""
    k = token_ids.shape[1]
    hidden = backbone.embed_tokens(token_ids)
    device = hidden.device
    positions = torch.arange(start, start + k, device=device).view(1, 1, k).expand(3, 1, k)
    rotary = backbone.rotary_emb(hidden, positions)
    query = torch.arange(k, device=device)[:, None]
    keys = torch.arange(cached + k, device=device)[None, :]
    mask = (keys <= cached + query)[None, None]
    out, _ = _layers(backbone, hidden, rotary, mask, None, past)
    return out


def speculate_embeds(
    backbone: Qwen3_5Backbone,
    weight: torch.Tensor,
    embeds: torch.Tensor,
    positions: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int,
    *,
    gather: torch.Tensor,
    gathered: list[torch.Tensor],
    draft: Callable[[torch.Tensor], Sequence[int]],
    probs: list[list[float]] | None = None,
    margin: float = SPEC_MARGIN,
) -> list[list[int]]:
    """``greedy_embeds``' tokens for one unpadded prompt, checked from a draft instead of decoded one by one.

    The prefill gathers its readouts at ``gather`` (appended to ``gathered``), and ``draft`` turns them into the tokens
    it expects. Each round is one forward over the tokens so far from the prefill's cache: a token is kept while it is
    the arg-max after the ones before it, the first that is not becomes the arg-max, and the draft goes on after it.
    A near tie anywhere (under ``margin``) hands the decode to today's steps, from the same prefill."""
    if embeds.shape[0] != 1:
        raise ValueError("a draft is checked for one prompt at a time")
    length = embeds.shape[1]
    mask = torch.ones((1, length), dtype=torch.long, device=embeds.device)
    rotary = backbone.rotary_emb(embeds, positions)
    hidden, past = _layers(backbone, embeds, rotary, causal_mask(mask, length), None, None)
    rows = torch.arange(1, device=hidden.device)
    gathered.append(hidden[rows[:, None], gather.to(hidden.device)])
    if max_new_tokens < 1:
        return [[]]
    cursor = positions.amax(dim=(0, 2)) + 1
    first = logits_of(hidden, weight)[0]
    proposal = [int(t) for t in draft(gathered[-1])][:max_new_tokens]
    checked = _check(backbone, weight, past, length, int(cursor[0]), first, proposal, max_new_tokens, eos_token_id, margin)
    if checked is None:
        return _decode(
            backbone, weight, hidden, past, cursor, mask, max_new_tokens, eos_token_id, pad_token_id, probs=probs
        )
    tokens, chosen = checked
    if probs is not None:
        probs[0].extend(chosen)
    return [tokens]


def _check(
    backbone: Qwen3_5Backbone,
    weight: torch.Tensor,
    past: list[LayerState],
    cached: int,
    start: int,
    first: torch.Tensor,
    proposal: list[int],
    limit: int,
    eos_token_id: int | None,
    margin: float,
) -> tuple[list[int], list[float]] | None:
    """The rounds: (the tokens greedy decoding writes, without the end token, and each one's probability), or None at
    a near tie. Every round fixes at least one more position, so there are at most ``limit`` + 1."""
    seq = list(proposal)
    for _ in range(limit + 1):
        rows = [first]
        if seq:
            hidden = extend(backbone, torch.tensor([seq], device=first.device), past, cached, start)
            rows += list(F.linear(hidden[0].to(weight.dtype), weight).float())
        kept: list[int] = []
        chosen: list[float] = []
        for index, row in enumerate(rows):
            if index == limit:
                return kept, chosen
            top = torch.topk(row, 2)
            if float(top.values[0] - top.values[1]) < margin:
                return None
            best = int(top.indices[0])
            if eos_token_id is not None and best == eos_token_id:
                return kept, chosen
            if index < len(seq) and seq[index] == best:
                kept.append(best)
                chosen.append(float(torch.softmax(row, dim=-1)[best]))
                continue
            seq = [*seq[:index], best, *seq[index + 1 :]][:limit]
            break
    return None
