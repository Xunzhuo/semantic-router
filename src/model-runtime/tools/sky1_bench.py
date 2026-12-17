"""Prefill-only latency of a Sky-1 decision step (schema sky1-decision-v0.2) on one GPU, before the sky1 family
exists: the step request rendered as the schema's format.rendering says (the system turn, the screenshot, an
optional audio clip, the state and every question of the step with its options under answer codes, the generation
prompt and one answer marker per question), one forward of a Transformers checkpoint, and the readouts the family
will run: the code readout at each marker and the point head over the screenshot's image tokens.

    python tools/sky1_bench.py --model google/gemma-4-12B-it --schema sky1_decision_v0.json \
        --budget 560 --budget 1120 --batch 1 --batch 4 --audio 0 --audio 5 --out record.json

Reports the median and 90th percentile of the forward (and of forward plus readouts) per configuration, the
input tokens and the image tokens. Weights load in bf16 straight to the device; the point head is random (its
cost, not its answers, is measured).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import string
import time
from typing import Any

import torch

STEP = ("state", "action", "target", "point", "app")


def answer_codes(tok: Any, n: int = 255) -> tuple[list[str], list[int]]:
    codes, ids = [], []
    for code in list(string.ascii_uppercase) + [
        "".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2)
    ]:
        enc = tok.encode(code, add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in ids:
            codes.append(code)
            ids.append(enc[0])
        if len(codes) == n:
            break
    return codes, ids


def step_text(
    schema: dict[str, Any], codes: list[str], elements: int, apps: list[str]
) -> tuple[str, list[str]]:
    """The state and the step's questions as format.rendering.user lays them out; returns (text, question names)."""
    qs = schema["questions"]
    state = "\n".join(
        [
            "OS: Windows",
            "Task: Open the quarterly report and sum column B",
            'Subgoal: Click the "Data" tab',
            "Recent actions:",
            '1. open_app("excel")',
            "2. click(512, 88)",
            "Elements:",
            *[
                f'[{i}] button "Item {i}" ({40 * i % 1000}, {300 + i}, 80, 24)'
                for i in range(1, elements + 1)
            ],
            "Apps: " + ", ".join(apps),
        ]
    )
    blocks, names = [], []
    for name in STEP:
        q = qs[name]
        lines = [f"{name}: {q['instructions']}"]
        if q["type"] != "point":
            if name == "target":
                options = [str(i) for i in range(1, elements + 1)] + ["none"]
                descs = [""] * len(options)
            elif name == "app":
                options, descs = list(apps), [""] * len(apps)
            else:
                options, descs = list(q["criteria"]), list(q["criteria"].values())
            lines += [
                f"{c}: {k}" + (f" - {d}" if d else "")
                for c, k, d in zip(codes, options, descs, strict=False)
            ]
        blocks.append("\n".join(lines))
        names.append(name)
    text = (
        "State:\n"
        + state
        + "\n\nQuestions:\n"
        + "\n\n".join(blocks)
        + "\n\nAnswer each question on its own line: its name, then its answer."
    )
    return text, names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--budget", type=int, action="append", default=[])
    ap.add_argument("--batch", type=int, action="append", default=[])
    ap.add_argument(
        "--audio",
        type=float,
        action="append",
        default=[],
        help="seconds of audio (0 for none)",
    )
    ap.add_argument("--elements", type=int, default=40)
    ap.add_argument(
        "--max-pixels",
        type=int,
        action="append",
        default=[],
        help="screenshot pixel budget for processors without a soft-token budget (Qwen: 28 x 28 pixels a token)",
    )
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import numpy as np
    import transformers
    from PIL import Image, ImageDraw
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    with open(a.schema) as f:
        schema = json.load(f)
    proc = AutoProcessor.from_pretrained(a.model)
    cfg = AutoConfig.from_pretrained(a.model)
    load = getattr(
        transformers, (cfg.architectures or [""])[0], AutoModelForImageTextToText
    )
    attn: Any = "sdpa"
    if getattr(cfg, "audio_config", None) is not None:  # audio towers run eager only
        attn = {
            k: "eager" if k.startswith("audio") else "sdpa"
            for k in cfg.to_dict()
            if k.endswith("_config")
        }
    model = load.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation=attn, device_map="cuda:0"
    ).eval()
    tok = proc.tokenizer
    codes, code_ids = answer_codes(tok)
    head_w = (
        model.get_output_embeddings()
        .weight[torch.tensor(code_ids, device="cuda:0")]
        .float()
    )
    hidden = int(getattr(cfg, "text_config", cfg).hidden_size)
    q_proj = torch.nn.Linear(
        hidden, 256, bias=False, device="cuda:0", dtype=torch.bfloat16
    )
    k_proj = torch.nn.Linear(
        hidden, 256, bias=False, device="cuda:0", dtype=torch.bfloat16
    )
    image_id = getattr(proc, "image_token_id", None) or tok.convert_tokens_to_ids(
        proc.image_token
    )

    img = Image.new("RGB", (1920, 1080), (238, 238, 242))
    draw = ImageDraw.Draw(img)
    for i in range(60):  # a busy window: toolbar rows, cells, text
        draw.rectangle(
            [
                20 + (i % 12) * 155,
                120 + (i // 12) * 160,
                160 + (i % 12) * 155,
                250 + (i // 12) * 160,
            ],
            outline=(90, 90, 110),
        )
        draw.text(
            (30 + (i % 12) * 155, 130 + (i // 12) * 160), f"cell {i}", fill=(20, 20, 30)
        )
    apps = ["excel", "notepad", "chrome", "outlook", "teams", "explorer"]
    text, names = step_text(schema, codes, a.elements, apps)
    suffix = "\n".join(f"{n}:" for n in names)
    rows = []
    budgets = a.budget or [560]
    if a.max_pixels:  # Qwen-style processors: the budget is pixels
        budgets = a.max_pixels
    for budget, seconds in itertools.product(budgets, a.audio or [0.0]):
        ip = proc.image_processor
        if hasattr(ip, "max_soft_tokens"):
            ip.max_soft_tokens = budget
        elif a.max_pixels:
            ip.max_pixels = budget
            if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
                ip.size = {**ip.size, "longest_edge": budget}
        content: list[dict[str, Any]] = [{"type": "image"}]
        kw: dict[str, Any] = {}
        if seconds > 0:
            content.append({"type": "audio"})
            kw["audio"] = [np.zeros(int(16000 * seconds), dtype=np.float32) + 1e-3]
        content.append({"type": "text", "text": text})
        msgs = [
            {"role": "system", "content": schema["format"]["rendering"]["system"]},
            {"role": "user", "content": content},
        ]
        prompt = proc.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for batch in a.batch or [1]:
            enc = proc(
                text=[prompt + suffix] * batch,
                images=[[img] for _ in range(batch)],
                return_tensors="pt",
                padding=True,
                **{k: v * batch for k, v in kw.items()},
            )
            enc = {
                k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in enc.items()
            }
            ids = enc["input_ids"]
            n_img = int((ids[0] == image_id).sum())
            colon = tok.convert_tokens_to_ids(":") if ":" in tok.get_vocab() else None
            pos = [
                j
                for j in range(ids.shape[1])
                if colon is not None and int(ids[0, j]) == colon
            ][-len(names) :]

            def once(
                enc: dict[str, Any] = enc, pos: list[int] = pos, ids: torch.Tensor = ids
            ) -> tuple[float, float]:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = model.model(**enc)
                    h = out.last_hidden_state
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    marks = (
                        h[:, pos].float() @ head_w.T
                    )  # the code readout at every marker
                    img_rows = h[0][ids[0] == image_id]
                    q = q_proj(h[:, pos[3]]) if len(pos) > 3 else q_proj(h[:, -1])
                    probs = torch.softmax(
                        (k_proj(img_rows) @ q[0]).float() / math.sqrt(256), -1
                    )
                    _ = (marks.softmax(-1).max(), probs.argmax())
                torch.cuda.synchronize()
                return (t1 - t0) * 1000, (time.perf_counter() - t0) * 1000

            for _ in range(3):
                once()
            fwd, total = zip(*[once() for _ in range(a.repeats)], strict=True)
            q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
            row = {
                "budget": budget,
                "audio_s": seconds,
                "batch": batch,
                "tokens": int(ids.shape[1]),
                "image_tokens": n_img,
                "markers": len(pos),
                "forward_ms_p50": round(statistics.median(fwd), 1),
                "forward_ms_p90": round(q(fwd, 0.9), 1),
                "with_readouts_ms_p50": round(statistics.median(total), 1),
                "with_readouts_ms_p90": round(q(total, 0.9), 1),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    meta = {
        "model": a.model,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attn": attn if isinstance(attn, str) else "sdpa, audio eager",
    }
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
