"""The Dashboard's RSI: where each decision of a recipe starts on its ladder, tuned from graded answers.

A recipe with a ladder (the agent-native recipes) starts each decision on one rung of it, such as plan on
strong with high effort and implement on general. Router Replay records which decision answered each request
and with which model, and graders, users and harnesses grade answers through the Router's outcome API:
good_fit, overprovisioned (a smaller model would have done), underpowered or failed. A decision whose
answers at its starting rung often fall short (underpowered or failed) moves up a rung; one whose answers are
often more than needed moves down. A move is proposed only when the lower bound of its rate, at 95%
confidence, clears the goal's threshold with enough graded answers, so a few unlucky answers move nothing.

The changes people accepted (the log the Dashboard keeps) keep the loop from chasing its own tail:
- a decision is weighed only on answers served at its current starting rung since its last change, and it
  moves again only once it has enough of them;
- each accepted move is checked: the share of the decision's answers that fall short after the move is
  compared with before, at fixed looks, and a clear worsening proposes a revert;
- a decision never moves back to the rung it left on the evidence that moved it. The move back needs new
  evidence about that rung, which only shadow answers on it give, and a rung that fell short twice, or the
  rung of a move that was reverted, stays held while its models are the same.

With shadow answers on (the Router's shadow dispatch, opt-in), a sampled copy of a decision's requests also
runs on the first model of the rung below its start, and Replay keeps that answer beside the served one.
Graded like served answers, shadow answers measure whether the rung below does as well, so a move down can
rest on graded answers, on shadow answers, or on both.

A proposal changes only the models a decision starts with, to another rung of the recipe's own ladder: no
rule, signal, ladder or model the recipe doesn't already use. It reads a snapshot of the Router's config and
never writes a configuration: the Dashboard validates a proposal with the Router and applies it only when
someone accepts it.

  python -m recipe_lab.rsi.dashboard check
  python -m recipe_lab.rsi.dashboard propose --config CONFIG [--records FILE | --mgmt-url URL]
      [--log FILE] [--recipe NAME] [--goal balanced|quality_first|cost_saver] [--min-answers 8]
  python -m recipe_lab.rsi.dashboard shadow-plan --config CONFIG [--recipe NAME]

propose prints the proposal as JSON on stdout, and its progress as one JSON object per line on stderr. The
log is the JSON list of the changes people decided on, each as propose returned it, plus its id, the time
(`at`) and the minimum in force (`min_answers`): an accepted one as applied, a rejected one with
`rejected: true`, and a move whose revert was rejected with `closed: kept`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

RIGHT = {"good_fit", "overprovisioned"}
SHORT = {"underpowered", "failed"}
VERDICTS = ("good_fit", "overprovisioned", "underpowered", "failed")
Z95 = 1.96
# The check after Accept reads its decision's answers at this many looks, one every min_answers answers.
CHECK_LOOKS = 3
# A rung a decision fell short on this many times stays held, whatever shadow answers say later.
STRIKES = 2
SERVED, SHADOW = "served", "shadow"
# Shadow dispatch's own outcomes say whether a shadow call ran (completed, failed or dropped), not how good
# its answer was: that's a grade like any other.
SHADOW_SOURCE = "shadow_dispatch"
SHADOW_REFUSED = {"budget_exhausted", "shadow_budget_exhausted", "budget_unpriced"}


@dataclass(frozen=True)
class Goal:
    id: str
    title: str
    summary: str
    # A decision moves up when the lower bound of its underpowered-or-failed rate reaches up_at, and down
    # when the lower bound of its overprovisioned rate reaches down_at, or when shadow answers show the rung
    # below falls short less than up_at.
    up_at: float
    down_at: float


GOALS = {
    goal.id: goal
    for goal in (
        Goal(
            "balanced",
            "Balanced",
            "Moves a decision up or down when its graded answers clearly ask for it.",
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


def wilson(hits: int, total: int, z: float = Z95) -> tuple[float, float]:
    """A rate's Wilson score interval; nothing is known of a rate without answers."""
    if total == 0:
        return 0.0, 1.0
    rate = hits / total
    centre = rate + z * z / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def wilson_lower(hits: int, total: int, z: float = Z95) -> float:
    """The lower bound of a rate's Wilson score interval."""
    return wilson(hits, total, z)[0] if total else 0.0


@dataclass
class Tally:
    """Graded answers by verdict."""

    good_fit: int = 0
    overprovisioned: int = 0
    underpowered: int = 0
    failed: int = 0

    @classmethod
    def of(cls, counts: dict | None) -> Tally:
        counts = counts or {}
        return cls(**{verdict: int(counts.get(verdict) or 0) for verdict in VERDICTS})

    def add(self, verdict: str) -> None:
        setattr(self, verdict, getattr(self, verdict) + 1)

    @property
    def graded(self) -> int:
        return self.good_fit + self.overprovisioned + self.underpowered + self.failed

    @property
    def short(self) -> int:
        return self.underpowered + self.failed

    @property
    def more(self) -> int:
        return self.overprovisioned

    def counts(self) -> dict[str, int]:
        return {
            "graded": self.graded,
            **{verdict: getattr(self, verdict) for verdict in VERDICTS},
        }


def short_difference(before: Tally, after: Tally) -> tuple[float, float, float]:
    """How much more of the answers fell short after than before, with its 95% interval: Newcombe's
    interval for a difference of rates, built from the two rates' Wilson intervals."""
    p1, p2 = before.short / before.graded, after.short / after.graded
    l1, u1 = wilson(before.short, before.graded)
    l2, u2 = wilson(after.short, after.graded)
    estimate = p2 - p1
    return (
        estimate,
        estimate - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2),
        estimate + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2),
    )


_FRACTION = re.compile(r"^(.*T\d{2}:\d{2}:\d{2})(\.\d+)?(.*)$")


def parse_time(value: Any) -> datetime | None:
    """An RFC 3339 time, such as Go writes with nanoseconds; None for anything else."""
    text = str(value or "").strip().replace("Z", "+00:00")
    match = _FRACTION.match(text)
    if match and match.group(2):
        text = match.group(1) + match.group(2)[:7] + match.group(3)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def iso(value: datetime | None) -> str | None:
    return (
        value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        if value
        else None
    )


@dataclass(frozen=True)
class Observation:
    """One graded answer of a decision: the answer a model served, or a shadow answer to the same request."""

    decision: str
    model: str
    verdict: str
    served_at: datetime | None
    graded_at: datetime | None
    kind: str = SERVED


def record_decision(record: dict) -> str:
    return str(
        record.get("decision")
        or (record.get("route_diagnostics") or {}).get("decision")
        or ""
    )


def observations(records: Iterable[dict]) -> list[Observation]:
    """Every graded answer in the records: the last grade of the served answer, and of each shadow answer
    that completed."""
    found = []
    for record in records:
        decision = record_decision(record)
        served = str(record.get("selected_model") or "")
        served_at = parse_time(record.get("timestamp"))
        shadows: set[str] = set()
        last: dict[str, tuple[str, datetime | None]] = {}
        for outcome in record.get("outcomes") or []:
            if (
                not isinstance(outcome, dict)
                or outcome.get("target", "model") != "model"
            ):
                continue
            ref = str(outcome.get("target_ref") or "")
            if outcome.get("source") == SHADOW_SOURCE:
                if outcome.get("verdict") == "completed" and ref:
                    shadows.add(ref)
                continue
            if outcome.get("verdict") in VERDICTS and (ref or served):
                last[ref or served] = (
                    outcome["verdict"],
                    parse_time(outcome.get("timestamp")) or served_at,
                )
        for model, (verdict, graded_at) in last.items():
            if model == served:
                found.append(
                    Observation(decision, model, verdict, served_at, graded_at)
                )
            elif model in shadows:
                found.append(
                    Observation(decision, model, verdict, served_at, graded_at, SHADOW)
                )
    return found


def tally(
    found: Iterable[Observation],
    models: set[str],
    kind: str,
    since: datetime | None,
) -> Tally:
    """The graded answers of some models, of one kind, served after since and graded since then."""
    counts = Tally()
    for item in fresh(found, models, kind, since):
        counts.add(item.verdict)
    return counts


def fresh(
    found: Iterable[Observation],
    models: set[str],
    kind: str,
    since: datetime | None,
) -> list[Observation]:
    picked = [
        item
        for item in found
        if item.kind == kind
        and item.model in models
        and (
            since is None
            or (
                item.served_at is not None
                and item.served_at > since
                and (item.graded_at or item.served_at) >= since
            )
        )
    ]
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    return sorted(picked, key=lambda item: item.graded_at or item.served_at or epoch)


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


def rung_models(ladder: list[list[dict]], rung: int) -> set[str]:
    return (
        {ref_key(ref)[0] for ref in ladder[rung]} if 0 <= rung < len(ladder) else set()
    )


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


def decision_shadow(decision: dict) -> list[str]:
    """The models a decision's router_replay plugin shadows, if any."""
    for plugin in decision.get("plugins") or []:
        if isinstance(plugin, dict) and plugin.get("type") == "router_replay":
            shadow = (plugin.get("configuration") or {}).get("shadow") or {}
            return [str(model) for model in shadow.get("models") or []]
    return []


@dataclass(frozen=True)
class Change:
    """An accepted change from the Dashboard's log."""

    id: str
    decision: str
    kind: str
    move: str
    from_rung: int
    to_rung: int
    from_models: frozenset[str]
    to_models: frozenset[str]
    at: datetime
    min_answers: int
    before: Tally
    closed: str
    rejected: bool
    entry: dict

    @classmethod
    def of(cls, entry: dict) -> Change | None:
        at = parse_time(entry.get("at"))
        if at is None or not entry.get("decision"):
            return None
        rungs = entry.get("rungs") or {}
        return cls(
            id=str(entry.get("id") or ""),
            decision=str(entry["decision"]),
            kind=str(entry.get("kind") or "move"),
            move=str(entry.get("move") or ""),
            from_rung=int(entry.get("from_rung") or 0),
            to_rung=int(entry.get("to_rung") or 0),
            from_models=frozenset(rungs.get("from") or []),
            to_models=frozenset(rungs.get("to") or []),
            at=at,
            min_answers=max(1, int(entry.get("min_answers") or 8)),
            before=Tally.of(entry.get("before")),
            closed=str(entry.get("closed") or ""),
            rejected=bool(entry.get("rejected")),
            entry=entry,
        )


@dataclass(frozen=True)
class Hold:
    """A rung a decision may not move back to: it fell short there, or a move to it was reverted."""

    rung: int
    why: str
    since: datetime
    models: frozenset[str]
    strikes: int


@dataclass
class Past:
    last: Change | None
    holds: dict[int, Hold]
    # When someone last rejected a move of the decision to a rung, since its last accepted change.
    rejected: dict[int, datetime]


def past_of(name: str, log: list[Change]) -> Past:
    mine = sorted(
        (change for change in log if change.decision == name and not change.rejected),
        key=lambda c: c.at,
    )
    last = mine[-1] if mine else None
    rejected: dict[int, datetime] = {}
    for change in log:
        if (
            change.decision == name
            and change.rejected
            and (last is None or change.at > last.at)
        ):
            rejected[change.to_rung] = max(
                change.at, rejected.get(change.to_rung, change.at)
            )
    holds: dict[int, Hold] = {}
    strikes: Counter[int] = Counter()
    for change in mine:
        if change.kind == "revert":
            why = "reverted"
        elif change.move == "up":
            why = "fell_short"
        else:
            continue
        strikes[change.from_rung] += 1
        holds[change.from_rung] = Hold(
            change.from_rung,
            why,
            change.at,
            change.from_models,
            strikes[change.from_rung],
        )
    return Past(last, holds, rejected)


def percent(value: float) -> str:
    return f"{value:.0%}"


def follow(change: Change, after: list[Observation]) -> dict:
    """The check of an accepted move: the share of the decision's answers that fell short after it, at each
    look, against before."""
    n = change.min_answers
    looks = min(CHECK_LOOKS, len(after) // n)
    seen = Tally()
    for item in after[: looks * n]:
        seen.add(item.verdict)
    check: dict[str, Any] = {
        "change": change.id,
        "decision": change.decision,
        "move": change.move,
        "from_rung": change.from_rung,
        "to_rung": change.to_rung,
        "at": iso(change.at),
        "needed": n,
        "graded": len(after),
        "look": looks,
        "looks": CHECK_LOOKS,
        "before": {
            **change.before.counts(),
            "rate": (
                change.before.short / change.before.graded
                if change.before.graded
                else None
            ),
        },
        "after": {
            **seen.counts(),
            "rate": seen.short / seen.graded if seen.graded else None,
        },
    }
    if change.closed:
        check.update(
            state=change.closed, summary="The revert was rejected; the move stays."
        )
        return check
    if looks == 0:
        missing = n - len(after)
        check.update(
            state="waiting",
            missing=missing,
            summary=f"Waiting for {missing} more graded {'answer' if missing == 1 else 'answers'} "
            f"({len(after)} of {n}).",
        )
        return check
    if not change.before.graded:
        check.update(
            state="passed",
            summary="No graded answers from before the move to compare with.",
        )
        return check
    estimate, low, high = short_difference(change.before, seen)
    check["difference"] = {"estimate": estimate, "low": low, "high": high}
    rates = (
        f"{seen.short} of {seen.graded} fell short after the move, against {change.before.short} of "
        f"{change.before.graded} before"
    )
    if low > 0:
        check.update(
            state="worse",
            summary=f"Worse: {rates} (at least {low * 100:.0f} points more at 95% confidence).",
        )
    elif looks >= CHECK_LOOKS:
        check.update(
            state="passed", summary=f"Passed after {seen.graded} answers: {rates}."
        )
    else:
        next_look = (looks + 1) * n
        check.update(
            state="holding",
            missing=next_look - len(after),
            summary=f"Holding: {rates}. Next look at {next_look} answers.",
        )
    return check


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


def shadow_follow(
    decision: dict, ladder: list[list[dict]], to_rung: int
) -> dict | None:
    """A decision's shadow follows its start to the rung below the new one, or goes on the lowest rung."""
    current = decision_shadow(decision)
    if not current:
        return None
    below = ladder[to_rung - 1][0]["model"] if to_rung > 0 else None
    return {"from": current, "to": [below] if below else []}


def same_refs(left: Any, right: Any) -> bool:
    """Model refs compared as JSON values, so 1 and 1.0 agree."""
    return json.loads(json.dumps(left or [])) == json.loads(json.dumps(right or []))


@dataclass
class Weighed:
    entry: dict
    change: dict | None = None
    check: dict | None = None


def held_reason(hold: Hold, below: bool, shadow: Tally | None, n: int) -> str:
    place = f"rung {hold.rung + 1}"
    if hold.why == "reverted":
        why = f"Held: a move to {place} was reverted because its answers got worse"
    else:
        why = f"Held: it moved up from {place} because answers fell short there"
    if hold.strikes >= STRIKES:
        return f"{why}, more than once, so it doesn't go back."
    if not below:
        return f"{why}."
    have = shadow.graded if shadow else 0
    return f"{why}; going back needs shadow answers that show {place} does well ({have} of {n} graded)."


def weigh(
    decision: dict,
    rung: int,
    ladder: list[list[dict]],
    found: list[Observation],
    answers: list[tuple[str, datetime | None]],
    goal: Goal,
    n: int,
    past: Past,
) -> Weighed:
    """One decision: its fresh graded answers at its starting rung, its check, and the move they ask for."""
    name = str(decision.get("name"))
    last = past.last
    since = last.at if last else None
    models = rung_models(ladder, rung)
    served_list = fresh(found, models, SERVED, since)
    served = Tally()
    for item in served_list:
        served.add(item.verdict)
    below = rung_models(ladder, rung - 1)
    shadow = tally(found, below, SHADOW, since) if rung > 0 else None
    count = len(
        [
            1
            for model, at in answers
            if model in models and (since is None or (at is not None and at > since))
        ]
    )
    entry: dict[str, Any] = {
        "name": name,
        "description": decision.get("description") or "",
        "rung": rung,
        "starts_on": refs_label(decision.get("modelRefs") or ladder[rung]),
        "since": iso(since),
        "answers": count,
        **served.counts(),
        "needed": n,
        "missing": max(0, n - served.graded),
        "move": None,
    }
    configured = decision_shadow(decision)
    if shadow is not None and (shadow.graded or configured):
        low, high = wilson(shadow.short, shadow.graded)
        entry["shadow"] = {
            "rung": rung - 1,
            "models": configured,
            **shadow.counts(),
            "short_low": low if shadow.graded else None,
            "short_high": high if shadow.graded else None,
        }
    weighed = Weighed(entry)

    if last and last.kind == "move":
        current = same_refs(decision.get("modelRefs"), last.entry.get("to"))
        check = follow(last, served_list) if current else None
        if check is None:
            # Someone changed the decision's models since: the log no longer says where it starts.
            check = {
                "change": last.id,
                "decision": name,
                "move": last.move,
                "from_rung": last.from_rung,
                "to_rung": last.to_rung,
                "at": iso(last.at),
                "state": "superseded",
                "summary": "The decision's models were changed since, so the check stopped.",
            }
        weighed.check = check
        if check["state"] == "worse":
            restore = last.entry
            change = {
                "decision": name,
                "kind": "revert",
                "move": "down" if last.move == "up" else "up",
                "from_rung": rung,
                "to_rung": last.from_rung,
                "from": decision.get("modelRefs"),
                "to": restore.get("from"),
                "rungs": {
                    "from": sorted(models),
                    "to": sorted(rung_models(ladder, last.from_rung)),
                },
                "reverts": last.id,
                "basis": "check",
                "before": served.counts(),
            }
            moved = restore.get("no_reading_start")
            if moved:
                change["no_reading_start"] = {
                    "from": moved.get("to"),
                    "to": moved.get("from"),
                }
            follows = shadow_follow(decision, ladder, last.from_rung)
            if follows:
                change["shadow"] = follows
            entry.update(
                move=change["move"],
                to_rung=last.from_rung,
                ends_on=refs_label(restore.get("from") or ladder[last.from_rung]),
                state="revert",
                basis="check",
                reason="Its answers got worse after the move.",
                detail=check["summary"],
            )
            weighed.change = change
            return weighed
    if last and served.graded < n:
        missing = n - served.graded
        if weighed.check and weighed.check["state"] == "superseded":
            what = "Its models were changed by hand"
        else:
            what = f"It moved {last.move if last.kind == 'move' else 'back'}"
        entry.update(
            state="checking",
            reason=(
                f"{what}; it needs {missing} more graded {'answer' if missing == 1 else 'answers'} at its "
                f"start since then ({served.graded} of {n})."
            ),
        )
        return weighed
    if served.graded < n:
        if not count:
            entry.update(state="no_answers", reason="No answers yet.")
        elif not served.graded:
            entry.update(
                state="too_few",
                reason=f"No graded answers yet: {count} {'answer' if count == 1 else 'answers'}, none graded.",
            )
        else:
            missing = n - served.graded
            entry.update(
                state="too_few",
                reason=f"Needs {missing} more graded {'answer' if missing == 1 else 'answers'} "
                f"({served.graded} of {n}).",
            )
        return weighed

    graded = served.graded
    up_bound = wilson_lower(served.short, graded)
    down_bound = wilson_lower(served.more, graded)
    up = up_bound >= goal.up_at
    graded_down = down_bound >= goal.down_at
    shadow_good = shadow_bad = False
    if shadow is not None and shadow.graded >= n:
        low, high = wilson(shadow.short, shadow.graded)
        shadow_good, shadow_bad = high < goal.up_at, low >= goal.up_at
    short_text = (
        f"{served.short} of {graded} graded answers fell short ({percent(served.short / graded)}; at "
        f"least {percent(up_bound)} at 95% confidence, against {goal.title}'s {percent(goal.up_at)})"
    )
    more_text = (
        f"{served.more} of {graded} graded answers were more than needed ({percent(served.more / graded)}; at "
        f"least {percent(down_bound)} at 95% confidence, against {goal.title}'s {percent(goal.down_at)})"
    )
    if shadow is not None and shadow.graded:
        low, high = wilson(shadow.short, shadow.graded)
        good_below = (
            f"on the rung below, {shadow.graded - shadow.short} of {shadow.graded} shadow answers to the same "
            f"requests were good (at most {percent(high)} fall short at 95% confidence, under "
            f"{goal.title}'s {percent(goal.up_at)})"
        )
        short_below = (
            f"on the rung below, {shadow.short} of {shadow.graded} shadow answers to the same requests fell "
            f"short (at least {percent(low)} at 95% confidence)"
        )
    else:
        good_below = short_below = ""

    if up:
        direction, to_rung, basis = "up", rung + 1, "graded"
        detail = sentence(short_text)
    elif (graded_down or shadow_good) and not shadow_bad:
        direction, to_rung = "down", rung - 1
        basis = (
            "both"
            if graded_down and shadow_good
            else "shadow" if shadow_good else "graded"
        )
        detail = sentence(
            "; ".join(
                ([more_text] if graded_down else [])
                + ([good_below] if shadow_good else [])
            )
        )
    elif graded_down and shadow_bad:
        entry.update(
            state="shadow_short",
            reason="Shadow answers fall short on the rung below.",
            detail=sentence(f"{more_text}, but {short_below}"),
        )
        return weighed
    else:
        entry.update(
            state="good_fit",
            reason=f"Good fit: {served.good_fit} of {graded} graded answers.",
            detail=(
                f"{served.good_fit} of {graded} graded answers were a good fit; neither falling short (at "
                f"least {percent(up_bound)}) nor more than needed (at least {percent(down_bound)}) reaches "
                f"{goal.title}'s {percent(goal.up_at)} and {percent(goal.down_at)}."
            ),
        )
        return weighed

    if not 0 <= to_rung < len(ladder):
        top = direction == "up"
        entry.update(
            state="highest" if top else "lowest",
            reason=(
                f"Already on the {'highest' if top else 'lowest'} rung: "
                + (
                    f"{served.short} of {graded} fell short."
                    if top
                    else f"{served.more} of {graded} were more than needed."
                )
            ),
            detail=detail,
        )
        return weighed
    hold = past.holds.get(to_rung)
    if hold and hold.models == frozenset(rung_models(ladder, to_rung)):
        # Only shadow answers on that rung, graded since the move, say anything new about it.
        lifted = direction == "down" and hold.strikes < STRIKES and shadow_good
        if not lifted:
            entry.update(
                state="held",
                reason=held_reason(hold, direction == "down", shadow, n),
                detail=detail,
            )
            return weighed
    rejected_at = past.rejected.get(to_rung)
    if rejected_at is not None:
        since_rejected = len(
            [
                item
                for item in served_list
                if (item.graded_at or item.served_at or rejected_at) > rejected_at
            ]
        )
        if since_rejected < n:
            missing = n - since_rejected
            entry.update(
                state="rejected",
                reason=(
                    f"Rejected; it's proposed again only after {missing} more graded "
                    f"{'answer' if missing == 1 else 'answers'} ({since_rejected} of {n})."
                ),
                detail=detail,
            )
            return weighed
    to = [dict(ref) for ref in ladder[to_rung]]
    entry.update(
        move=direction,
        to_rung=to_rung,
        ends_on=refs_label(to),
        state="move",
        basis=basis,
        reason=f"Starts a rung {'higher' if direction == 'up' else 'lower'}.",
        detail=detail,
    )
    if basis != "shadow":
        entry.update(
            rate=(served.short if direction == "up" else served.more) / graded,
            lower_bound=up_bound if direction == "up" else down_bound,
            threshold=goal.up_at if direction == "up" else goal.down_at,
        )
    weighed.change = {
        "decision": name,
        "kind": "move",
        "move": direction,
        "from_rung": rung,
        "to_rung": to_rung,
        "from": decision.get("modelRefs"),
        "to": to,
        "rungs": {"from": sorted(models), "to": sorted(rung_models(ladder, to_rung))},
        "basis": basis,
        "before": served.counts(),
    }
    return weighed


def sentence(text: str) -> str:
    return f"{text[0].upper()}{text[1:]}." if text else ""


def summary_of(changes: list[dict]) -> str:
    parts = []
    for change in changes:
        if change["kind"] == "revert":
            parts.append(f"revert {change['decision']}'s move")
        else:
            parts.append(
                f"{change['decision']} starts a rung {'higher' if change['move'] == 'up' else 'lower'}"
            )
    text = "; ".join(parts)
    return f"{text[0].upper()}{text[1:]}."


def shadow_spend(records: Iterable[dict], now: datetime) -> dict:
    """What shadow answers cost today (UTC), from the costs shadow dispatch accounted in Replay."""
    start = now.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    spent, currency, answered, refused = 0.0, "", 0, 0
    for record in records:
        for outcome in record.get("outcomes") or []:
            if not isinstance(outcome, dict) or outcome.get("source") != SHADOW_SOURCE:
                continue
            at = parse_time(outcome.get("timestamp")) or parse_time(
                record.get("timestamp")
            )
            if at is None or at < start:
                continue
            metadata = outcome.get("metadata") or {}
            with contextlib.suppress(TypeError, ValueError):
                spent += float(metadata.get("budget_accounted_cost") or 0)
            currency = currency or str(metadata.get("budget_currency") or "")
            if outcome.get("verdict") == "completed":
                answered += 1
            elif outcome.get("reason") in SHADOW_REFUSED:
                refused += 1
    return {
        "today": round(spent, 6),
        "currency": currency or "USD",
        "answers": answered,
        "refused": refused,
        "since": iso(start),
    }


def shadow_plan(config: dict, recipe_name: str | None) -> dict:
    """Where shadow answers would run: for each tunable decision above the lowest rung, the first model of
    the rung below its start."""
    recipe = active_recipe(config, recipe_name)
    if recipe is None:
        return {"plan": [], "skipped": [], "summary": "No active recipe."}
    ladder = ladder_of(recipe)
    plan, skipped = [], []
    for decision in recipe.get("decisions") or []:
        rung = start_rung(decision, ladder) if len(ladder) > 1 else None
        if rung is None:
            continue
        if rung == 0:
            skipped.append({"decision": decision.get("name"), "rung": 0})
            continue
        plan.append(
            {
                "decision": decision.get("name"),
                "rung": rung - 1,
                "model": ladder[rung - 1][0]["model"],
            }
        )
    return {"recipe": recipe.get("name"), "plan": plan, "skipped": skipped}


def propose(
    config: dict,
    records: list[dict],
    recipe_name: str | None,
    goal: Goal,
    min_answers: int,
    log: Iterable[dict] = (),
    now: datetime | None = None,
) -> dict:
    now = now or datetime.now(timezone.utc)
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
    found = observations(mine)
    served_graded = [item for item in found if item.kind == SERVED]
    stamps = [
        str(record.get("timestamp")) for record in mine if record.get("timestamp")
    ]
    base.update(
        recipe={"name": name, "decisions": len(recipe.get("decisions") or [])},
        evidence={
            "records": len(mine),
            "graded": len(served_graded),
            "shadow_graded": len(found) - len(served_graded),
            "since": min(stamps, default=None),
            "until": max(stamps, default=None),
        },
        shadow_spend=shadow_spend(mine, now),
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
    changes_log = [change for change in map(Change.of, log) if change is not None]
    by_decision: dict[str, list[Observation]] = {}
    for item in found:
        by_decision.setdefault(item.decision, []).append(item)
    answers: dict[str, list[tuple[str, datetime | None]]] = {}
    for record in mine:
        answers.setdefault(record_decision(record), []).append(
            (
                str(record.get("selected_model") or ""),
                parse_time(record.get("timestamp")),
            )
        )
    decisions, changes, checks = [], [], []
    others = {"moving": 0, "off_ladder": 0}
    for decision in recipe.get("decisions") or []:
        if (decision.get("retention") or {}).get("move"):
            others["moving"] += 1
            continue
        rung = start_rung(decision, ladder)
        if rung is None:
            others["off_ladder"] += 1
            continue
        decision_name = str(decision.get("name"))
        weighed = weigh(
            decision,
            rung,
            ladder,
            by_decision.get(decision_name, []),
            answers.get(decision_name, []),
            goal,
            min_answers,
            past_of(decision_name, changes_log),
        )
        decisions.append(weighed.entry)
        if weighed.check:
            checks.append(weighed.check)
        if weighed.change:
            change = weighed.change
            moved = change.get("no_reading_start") or (
                no_reading_start(recipe, decision_name, change["to"])
                if change["kind"] == "move"
                else None
            )
            if moved:
                change["no_reading_start"] = moved
            if change["kind"] == "move":
                follows = shadow_follow(decision, ladder, change["to_rung"])
                if follows:
                    change["shadow"] = follows
            changes.append(change)
    base.update(decisions=decisions, changes=changes, checks=checks, others=others)
    if changes:
        status, summary = "proposed", summary_of(changes)
    elif not any(entry["graded"] >= min_answers for entry in decisions) and not checks:
        status = "not_enough_evidence"
        summary = (
            f"Not enough graded answers yet: {len(served_graded)} graded across {len(decisions)} decisions, and a "
            f"decision needs {min_answers} at its starting rung. Grade answers in Replay, or let graders and "
            "users do it."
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
    run.add_argument("--log", default=None, help="the accepted changes, as a JSON list")
    run.add_argument("--now", default=None, help=argparse.SUPPRESS)
    plan = sub.add_parser("shadow-plan")
    plan.add_argument("--config", required=True, help="a snapshot of the Router config")
    plan.add_argument("--recipe", default=None)
    args = parser.parse_args(argv)
    if args.cmd == "check":
        print(json.dumps(check()))
        return 0
    progress("reading_config")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if args.cmd == "shadow-plan":
        print(json.dumps(shadow_plan(config, args.recipe)))
        return 0
    progress("reading_replay")
    records = read_records(args.mgmt_url, args.records)
    log = json.loads(Path(args.log).read_text(encoding="utf-8")) if args.log else []
    progress("weighing", records=len(records))
    proposal = propose(
        config,
        records,
        args.recipe,
        GOALS[args.goal],
        max(1, args.min_answers),
        log=log if isinstance(log, list) else [],
        now=parse_time(args.now) if args.now else None,
    )
    progress("done", status=proposal["status"])
    print(json.dumps(proposal))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
