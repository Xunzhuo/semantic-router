"""The Dashboard's RSI: where each decision of a recipe starts on its ladder, tuned from graded answers.

A recipe with a ladder (the agent-native recipes) starts each decision on one rung of it, such as plan on
strong with high effort and implement on general. Router Replay records which decision answered each request
and with which model, and graders, users and harnesses grade answers through the Router's outcome API:
good_fit, overprovisioned (a smaller model would have done), underpowered or failed. A decision whose
answers at its starting rung are often underpowered moves up a rung; one that is often overprovisioned moves
down. A move is proposed only when the lower bound of its rate, at 95% confidence, clears the goal's
threshold with enough graded answers, so a few unlucky answers move nothing.

The proposal changes only the models a decision starts with, to another rung of the recipe's own ladder: no
rule, signal, ladder or model the recipe doesn't already use. It reads a snapshot of the Router's config and
never writes a configuration: the Dashboard validates a proposal with the Router and applies it only when
someone accepts it.

  python -m recipe_lab.rsi.dashboard check
  python -m recipe_lab.rsi.dashboard propose --config CONFIG --mgmt-url URL [--recipe NAME]
      [--goal balanced|quality_first|cost_saver] [--min-answers 8] [--records FILE]

propose prints the proposal as JSON on stdout, and its progress as one JSON object per line on stderr.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

RIGHT = {"good_fit", "overprovisioned"}
VERDICTS = ("good_fit", "overprovisioned", "underpowered", "failed")
Z95 = 1.96


@dataclass(frozen=True)
class Goal:
    id: str
    title: str
    summary: str
    # A decision moves up when the lower bound of its underpowered-or-failed rate reaches up_at, and down
    # when the lower bound of its overprovisioned rate reaches down_at.
    up_at: float
    down_at: float


GOALS = {
    goal.id: goal
    for goal in (
        Goal(
            "balanced",
            "Balanced",
            "Moves a decision up or down when the graded answers clearly ask for it.",
            0.25,
            0.35,
        ),
        Goal(
            "quality_first",
            "Quality first",
            "Moves up sooner, and down only when answers are clearly more than needed.",
            0.15,
            0.5,
        ),
        Goal(
            "cost_saver",
            "Cost saver",
            "Moves down sooner, and up only when answers clearly fall short.",
            0.35,
            0.25,
        ),
    )
}


def progress(phase: str, **detail: Any) -> None:
    sys.stderr.write(json.dumps({"phase": phase, **detail}) + "\n")
    sys.stderr.flush()


def wilson_lower(hits: int, total: int, z: float = Z95) -> float:
    """The lower bound of a rate's Wilson score interval."""
    if total == 0:
        return 0.0
    rate = hits / total
    centre = rate + z * z / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return max(0.0, (centre - margin) / (1 + z * z / total))


def ref_key(ref: dict) -> tuple[str, str]:
    return str(ref.get("model") or ""), str(ref.get("reasoning_effort") or "")


def ladder_of(recipe: dict) -> list[list[dict]]:
    """The recipe's ladder: the rungs its moving decisions step along, each the models of one rung."""
    best: list[list[dict]] = []
    for decision in recipe.get("decisions") or []:
        if not (decision.get("retention") or {}).get("move") or not decision.get(
            "modelRefs"
        ):
            continue
        rungs: dict[int, list[dict]] = {}
        for ref in decision["modelRefs"]:
            rungs.setdefault(int(ref.get("rung") or 0), []).append(
                {k: v for k, v in ref.items() if k != "rung"}
            )
        ladder = [rungs[index] for index in sorted(rungs)]
        if len(ladder) > len(best):
            best = ladder
    return best


def start_rung(decision: dict, ladder: list[list[dict]]) -> int | None:
    """The rung a decision starts on, as the Router places a session: the rung that holds the decision's first
    model with its effort, else the lowest rung that holds that model. The rest of its models are failovers.
    """
    refs = decision.get("modelRefs") or []
    if not refs or (decision.get("retention") or {}).get("move"):
        return None
    first = ref_key(refs[0])
    for index, rung in enumerate(ladder):
        if first in {ref_key(ref) for ref in rung}:
            return index
    for index, rung in enumerate(ladder):
        if first[0] in {ref_key(ref)[0] for ref in rung}:
            return index
    return None


def model_label(name: str) -> str:
    """A model's name without the connection a setup prefixes it with (gateway/vllm-sr/auto: vllm-sr/auto)."""
    parts = name.split("/")
    return "/".join(parts[1:]) if len(parts) > 2 else name


def refs_label(refs: list[dict]) -> str:
    """The first of some models with its effort, and how many follow it."""
    first = refs[0]
    effort = first.get("reasoning_effort")
    label = model_label(str(first.get("model") or "")) + (
        f" · {effort} effort" if effort else ""
    )
    return label + (f" +{len(refs) - 1}" if len(refs) > 1 else "")


def record_decision(record: dict) -> str:
    return str(
        record.get("decision")
        or (record.get("route_diagnostics") or {}).get("decision")
        or ""
    )


def record_verdict(record: dict) -> str | None:
    """The last grade of the answer the record's model gave, if any."""
    served = str(record.get("selected_model") or "")
    verdict = None
    for outcome in record.get("outcomes") or []:
        if not isinstance(outcome, dict) or outcome.get("target", "model") != "model":
            continue
        if outcome.get("target_ref") not in (None, "", served):
            continue
        if outcome.get("verdict") in VERDICTS:
            verdict = outcome["verdict"]
    return verdict


def active_recipe(config: dict, name: str | None) -> dict | None:
    recipes = [
        recipe for recipe in config.get("recipes") or [] if isinstance(recipe, dict)
    ]
    if name:
        return next((recipe for recipe in recipes if recipe.get("name") == name), None)
    default = next(
        (
            entry.get("recipe")
            for entry in config.get("entrypoints") or []
            if isinstance(entry, dict) and entry.get("default")
        ),
        None,
    )
    named = next((recipe for recipe in recipes if recipe.get("name") == default), None)
    return named or (recipes[0] if len(recipes) == 1 else None)


def weigh(
    decision: dict,
    rung: int,
    ladder: list[list[dict]],
    records: list[dict],
    goal: Goal,
    min_answers: int,
) -> dict:
    """One decision's graded answers at its starting rung, and the move they ask for."""
    models = {ref_key(ref)[0] for ref in ladder[rung]}
    counts: Counter[str] = Counter()
    for record in records:
        if str(record.get("selected_model") or "") not in models:
            continue
        verdict = record_verdict(record)
        if verdict:
            counts[verdict] += 1
    graded = sum(counts.values())
    short = counts["underpowered"] + counts["failed"]
    more = counts["overprovisioned"]
    entry: dict[str, Any] = {
        "name": decision.get("name"),
        "description": decision.get("description") or "",
        "rung": rung,
        "starts_on": refs_label(decision.get("modelRefs") or ladder[rung]),
        "answers": len(
            [
                record
                for record in records
                if str(record.get("selected_model") or "") in models
            ]
        ),
        "graded": graded,
        **{verdict: counts[verdict] for verdict in VERDICTS},
        "move": None,
    }
    if graded < min_answers:
        entry["reason"] = (
            f"{graded} graded {'answer' if graded == 1 else 'answers'}; a move needs {min_answers}."
        )
        return entry
    up_bound, down_bound = wilson_lower(short, graded), wilson_lower(more, graded)
    up, down = up_bound >= goal.up_at, down_bound >= goal.down_at
    if up and down:
        up, down = (
            up_bound - goal.up_at >= down_bound - goal.down_at,
            up_bound - goal.up_at < down_bound - goal.down_at,
        )
    if up:
        entry["reason"] = (
            f"{short} of {graded} graded answers were underpowered or failed ({short / graded:.0%}; at least "
            f"{up_bound:.0%} at 95% confidence). {goal.title} moves a decision up from {goal.up_at:.0%}"
        )
        if rung + 1 < len(ladder):
            entry.update(
                move="up",
                to_rung=rung + 1,
                ends_on=refs_label(ladder[rung + 1]),
                rate=short / graded,
                lower_bound=up_bound,
                threshold=goal.up_at,
            )
            entry["reason"] += "."
        else:
            entry["reason"] += ", but it already starts on the ladder's top rung."
    elif down:
        entry["reason"] = (
            f"{more} of {graded} graded answers were overprovisioned ({more / graded:.0%}; at least {down_bound:.0%} "
            f"at 95% confidence). {goal.title} moves a decision down from {goal.down_at:.0%}"
        )
        if rung > 0:
            entry.update(
                move="down",
                to_rung=rung - 1,
                ends_on=refs_label(ladder[rung - 1]),
                rate=more / graded,
                lower_bound=down_bound,
                threshold=goal.down_at,
            )
            entry["reason"] += "."
        else:
            entry["reason"] += ", but it already starts on the ladder's lowest rung."
    else:
        entry["reason"] = (
            f"{counts['good_fit']} of {graded} graded answers were a good fit; neither underpowered and failed "
            f"(at least {up_bound:.0%}) nor overprovisioned (at least {down_bound:.0%}) reaches {goal.title}'s "
            f"{goal.up_at:.0%} and {goal.down_at:.0%}."
        )
    return entry


def no_reading_start(recipe: dict, decision: str, to: list[dict]) -> dict | None:
    """Where an instruction the decision model gives no reading starts, when the recipe starts it on one of the
    moving decision's models: it moves with the decision, to the new rung's first model.
    """
    start = (recipe.get("no_reading") or {}).get("start")
    if (
        not isinstance(start, dict)
        or start.get("decision") != decision
        or not start.get("model")
    ):
        return None
    moved = {"decision": decision, "model": to[0]["model"]}
    if to[0].get("reasoning_effort"):
        moved["reasoning_effort"] = to[0]["reasoning_effort"]
    return {"from": dict(start), "to": moved}


def propose(
    config: dict,
    records: list[dict],
    recipe_name: str | None,
    goal: Goal,
    min_answers: int,
) -> dict:
    recipe = active_recipe(config, recipe_name)
    base: dict[str, Any] = {
        "goal": {
            "id": goal.id,
            "title": goal.title,
            "up_at": goal.up_at,
            "down_at": goal.down_at,
            "min_answers": min_answers,
        }
    }
    if recipe is None:
        return {
            **base,
            "status": "not_tunable",
            "summary": "No active recipe to tune: name the recipe.",
        }
    name = str(recipe.get("name"))
    mine = [record for record in records if record.get("recipe") in (None, "", name)]
    graded = [record for record in mine if record_verdict(record)]
    base.update(
        recipe={"name": name, "decisions": len(recipe.get("decisions") or [])},
        evidence={
            "records": len(mine),
            "graded": len(graded),
            "since": min(
                (
                    str(record.get("timestamp"))
                    for record in mine
                    if record.get("timestamp")
                ),
                default=None,
            ),
            "until": max(
                (
                    str(record.get("timestamp"))
                    for record in mine
                    if record.get("timestamp")
                ),
                default=None,
            ),
        },
    )
    ladder = ladder_of(recipe)
    if len(ladder) < 2:
        return {
            **base,
            "status": "not_tunable",
            "summary": "This recipe has no ladder of two or more rungs, so there's no rung to move a decision to.",
        }
    base["ladder"] = [
        {"rung": index, "label": refs_label(rung), "models": rung}
        for index, rung in enumerate(ladder)
    ]
    decisions, changes = [], []
    by_decision: dict[str, list[dict]] = {}
    for record in mine:
        by_decision.setdefault(record_decision(record), []).append(record)
    for decision in recipe.get("decisions") or []:
        rung = start_rung(decision, ladder)
        if rung is None:
            continue
        entry = weigh(
            decision,
            rung,
            ladder,
            by_decision.get(str(decision.get("name")), []),
            goal,
            min_answers,
        )
        decisions.append(entry)
        if entry["move"]:
            change = {
                "decision": entry["name"],
                "move": entry["move"],
                "from_rung": rung,
                "to_rung": entry["to_rung"],
                "from": decision.get("modelRefs"),
                "to": [dict(ref) for ref in ladder[entry["to_rung"]]],
            }
            moved = no_reading_start(recipe, entry["name"], change["to"])
            if moved:
                change["no_reading_start"] = moved
            changes.append(change)
    base["decisions"] = decisions
    base["changes"] = changes
    tunable = len(decisions)
    if changes:
        moved = "; ".join(
            f"{change['decision']} starts a rung {'higher' if change['move'] == 'up' else 'lower'}"
            for change in changes
        )
        status, summary = "proposed", f"{moved[0].upper()}{moved[1:]}."
    elif not any(entry["graded"] >= min_answers for entry in decisions):
        status = "not_enough_evidence"
        summary = (
            f"Not enough graded answers yet: {len(graded)} graded across {tunable} decisions, and a decision needs "
            f"{min_answers} at its starting rung. Grade answers in Replay, or let graders and users do it."
        )
    else:
        status, summary = (
            "no_change",
            "The graded answers hold every decision where it starts.",
        )
    return {**base, "status": status, "summary": summary}


def read_records(mgmt_url: str | None, path: str | None) -> list[dict]:
    if path:
        from recipe_lab.rsi.replay_evidence import load_records

        return load_records(path)
    from recipe_lab.rsi.live.replay_api import fetch_records

    return fetch_records(mgmt_url or "http://127.0.0.1:8080")


def check() -> dict:
    numpy = importlib.util.find_spec("numpy")
    from recipe_lab import __version__

    return {
        "ok": True,
        "engine": f"recipe-lab {__version__}",
        # The CLI's domain engine (vllm-sr rsi autotune) needs numpy; the Dashboard's tuning doesn't.
        "numpy": bool(numpy),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m recipe_lab.rsi.dashboard")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    run = sub.add_parser("propose")
    run.add_argument("--config", required=True, help="a snapshot of the Router config")
    run.add_argument(
        "--recipe",
        default=None,
        help="the recipe to tune; default: the default entrypoint's",
    )
    run.add_argument("--goal", default="balanced", choices=sorted(GOALS))
    run.add_argument("--min-answers", type=int, default=8)
    run.add_argument(
        "--mgmt-url",
        default=None,
        help="the Router's management API, for Router Replay",
    )
    run.add_argument(
        "--records",
        default=None,
        help="replay records from a file instead of the Router",
    )
    args = parser.parse_args(argv)
    if args.cmd == "check":
        print(json.dumps(check()))
        return 0
    progress("reading_config")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    progress("reading_replay")
    records = read_records(args.mgmt_url, args.records)
    progress("weighing", records=len(records))
    proposal = propose(
        config, records, args.recipe, GOALS[args.goal], max(1, args.min_answers)
    )
    progress("done", status=proposal["status"])
    print(json.dumps(proposal))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
