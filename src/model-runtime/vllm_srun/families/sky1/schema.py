"""The Sky-1 decision schema (``sky1-decision-v0.x``): one JSON file that training, this runtime and the
harness read. A request names its questions; the package's schema gives each one its type, instructions and
options. Options come from the schema's ``criteria`` (choice), are ``no``/``yes`` (noul) or the ``levels``
(score), or are supplied by the request where the schema says ``criteria_from`` (the element ids of a target
question, the apps of an app question). A point question has no options: it is answered with a point.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...errors import INVALID_QUESTION, QuestionError

FORMAT_PREFIX = "sky1-decision-v0."
CODE_TYPES = ("choice", "noul", "score")
POINT = "point"
BINS = "bins"  # (f): point_x / point_y, the 0..1000 grid in bins, read as answer codes at their markers
BIN_COUNT = 250  # bins of 4 on the 0..1000 grid
# training's decision/render.py BIN_TEXT, word for word: a bins question names its codes in its instructions
BIN_TEXT = {
    "point_x": "Where is the target from left to right? Answer with the code of its column: the screenshot's width "
    "is split into {n} equal columns, coded {first} at the left edge to {last} at the right edge.",
    "point_y": "Where is the target from top to bottom? Answer with the code of its row: the screenshot's height is "
    "split into {n} equal rows, coded {first} at the top edge to {last} at the bottom edge.",
}
NOUL_KEYS = ("no", "yes")
MIN_OPTIONS, MAX_OPTIONS = 2, 255
OS_NAMES = {"windows": "Windows", "macos": "macOS", "linux": "Linux"}


@dataclass(frozen=True)
class Question:
    name: str
    type: str
    instructions: str
    options: tuple[str, ...] = ()
    descriptions: tuple[str, ...] = ()


class Schema:
    """A package's schema document, read once at load."""

    def __init__(
        self, doc: Mapping[str, Any], codes: Sequence[str] = (), *, bins: bool = False
    ):
        ident = str(doc.get("schema", ""))
        if not ident.startswith(FORMAT_PREFIX):
            raise ValueError(f"not a Sky-1 decision schema: {ident!r}")
        self.id = ident
        rendering = doc["format"]["rendering"]
        self.system = str(rendering["system"])
        self._questions: dict[str, Mapping[str, Any]] = dict(doc["questions"])
        if (
            bins and len(codes) >= BIN_COUNT
        ):  # a package trained with (f) reads point_x and point_y
            for name, text in BIN_TEXT.items():
                self._questions.setdefault(
                    name,
                    {
                        "type": BINS,
                        "instructions": text.format(
                            n=BIN_COUNT, first=codes[0], last=codes[BIN_COUNT - 1]
                        ),
                    },
                )

    def question(self, name: str, options: Sequence[str] | None = None) -> Question:
        """The named question with its options in code order; ``options`` where the request supplies them."""
        q = self._questions.get(name)
        if q is None:
            raise QuestionError(INVALID_QUESTION, f"no question {name!r} in {self.id}")
        kind, instructions = str(q["type"]), str(q["instructions"])
        if kind == BINS:
            if options:
                raise QuestionError(
                    INVALID_QUESTION, f"{name}: a bins question takes no options"
                )
            return Question(
                name,
                kind,
                instructions,
                tuple(str(k) for k in range(BIN_COUNT)),
                ("",) * BIN_COUNT,
            )
        if kind == POINT:
            if options:
                raise QuestionError(
                    INVALID_QUESTION, f"{name}: a point question takes no options"
                )
            return Question(name, kind, instructions)
        if kind == "noul":
            keys: tuple[str, ...] = NOUL_KEYS
            descs: tuple[str, ...] = ("", "")
        elif kind == "score":
            keys = tuple(str(level) for level in q["levels"])
            descs = ("",) * len(keys)
            if q.get(
                "meaning"
            ):  # training reads a score question with its meaning (decision/requests.py)
                instructions = f"{instructions} ({q['meaning']})"
        elif "criteria_from" in q:
            if not options:
                raise QuestionError(
                    INVALID_QUESTION,
                    f"{name}: the request supplies this question's options",
                )
            keys, descs = tuple(str(o) for o in options), ("",) * len(options)
        else:
            criteria = q["criteria"]
            keys = tuple(str(k) for k in criteria)
            descs = tuple(str(criteria[k]) for k in criteria)
        if options and "criteria_from" not in q:
            raise QuestionError(
                INVALID_QUESTION, f"{name}: the schema fixes this question's options"
            )
        if not MIN_OPTIONS <= len(keys) <= MAX_OPTIONS:
            raise QuestionError(
                INVALID_QUESTION, f"{name}: {len(keys)} options (2 to {MAX_OPTIONS})"
            )
        if len(set(keys)) != len(keys):
            raise QuestionError(INVALID_QUESTION, f"{name}: options repeat")
        return Question(name, kind, instructions, keys, descs)


def state_text(state: Mapping[str, Any]) -> str:
    """The state as training renders it: OS, task, subgoal, recent
    actions (numbered, or none), elements, apps, then what was heard."""
    lines = [
        f"OS: {OS_NAMES.get(str(state.get('os', 'windows')).lower(), 'Windows')}",
        f"Task: {state.get('task', '')}",
    ]
    if state.get("subgoal"):
        lines.append(f"Subgoal: {state['subgoal']}")
    recent = [str(a) for a in state.get("recent_actions") or []][-8:]
    lines += (
        ["Recent actions:", *[f"{i}. {a}" for i, a in enumerate(recent, 1)]]
        if recent
        else ["Recent actions: none"]
    )
    elements = [str(e) for e in state.get("elements") or []]
    if elements:
        lines += ["Elements:", *elements]
    apps = [str(a) for a in state.get("apps") or []]
    if apps:
        lines.append("Apps: " + ", ".join(apps))
    if state.get("heard"):
        lines.append(f"Heard: {state['heard']}")
    return "\n".join(lines)
