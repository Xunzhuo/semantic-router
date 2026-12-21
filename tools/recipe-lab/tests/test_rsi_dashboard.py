"""The Dashboard's RSI moves a decision's starting rung only on clear graded evidence, checks every move it
makes, and never chases its own tail."""

import json
from datetime import datetime, timedelta, timezone

import yaml
from recipe_lab.rsi import dashboard

LADDER = [
    {"model": "local/small"},
    {"model": "local/medium", "rung": 1, "reasoning_effort": "high"},
    {"model": "gateway/large", "rung": 2, "reasoning_effort": "low"},
    {"model": "gateway/large", "rung": 3, "reasoning_effort": "high"},
]
BASE = datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc)
BALANCED = dashboard.GOALS["balanced"]


def config() -> dict:
    return {
        "entrypoints": [
            {
                "model_names": ["vllm-sr/software-engineering"],
                "recipe": "software-engineering",
                "default": True,
            }
        ],
        "recipes": [
            {
                "name": "software-engineering",
                "decisions": [
                    {
                        "name": "escalate",
                        "retention": {"move": "up"},
                        "modelRefs": LADDER,
                    },
                    {
                        "name": "implement",
                        "modelRefs": [
                            {"model": "local/medium", "reasoning_effort": "high"}
                        ],
                    },
                    {
                        "name": "plan",
                        "modelRefs": [
                            {"model": "gateway/large", "reasoning_effort": "high"}
                        ],
                    },
                    {"name": "quick", "modelRefs": [{"model": "local/small"}]},
                    {"name": "titles", "modelRefs": [{"model": "free/pool"}]},
                ],
            }
        ],
    }


def three_rungs(start: list[dict] | None = None) -> dict:
    """A recipe whose rungs each hold one model of their own: small, medium and large."""
    return {
        "recipes": [
            {
                "name": "software-engineering",
                "no_reading": {
                    "action": "hold",
                    "start": {"decision": "implement", "model": "local/medium"},
                },
                "decisions": [
                    {
                        "name": "escalate",
                        "retention": {"move": "up"},
                        "modelRefs": [
                            {"model": "local/small"},
                            {"model": "local/medium", "rung": 1},
                            {"model": "gateway/large", "rung": 2},
                        ],
                    },
                    {
                        "name": "implement",
                        "modelRefs": start or [{"model": "local/medium"}],
                    },
                ],
            }
        ]
    }


def graded(
    decision: str,
    model: str,
    verdicts: dict[str, int] | list[str],
    start: int = 0,
    at: datetime = BASE,
    shadow: dict[str, str] | None = None,
) -> list[dict]:
    """Graded answers of a decision by a model, a second apart from at. shadow names a model whose shadow
    answer to the same request completed and got the given verdict."""
    order = (
        [verdict for verdict, count in verdicts.items() for _ in range(count)]
        if isinstance(verdicts, dict)
        else list(verdicts)
    )
    records = []
    for offset, verdict in enumerate(order):
        index = start + offset
        when = at + timedelta(seconds=offset + 1)
        stamp = when.isoformat().replace("+00:00", "Z")
        outcomes = [
            {
                "source": "grader",
                "target": "model",
                "target_ref": model,
                "verdict": verdict,
                "timestamp": stamp,
            }
        ]
        for shadow_model, shadow_verdict in (shadow or {}).items():
            outcomes += [
                {
                    "source": "shadow_dispatch",
                    "target": "model",
                    "target_ref": shadow_model,
                    "verdict": "completed",
                    "timestamp": stamp,
                    "metadata": {
                        "budget_accounted_cost": "0.01",
                        "budget_currency": "USD",
                    },
                },
                {
                    "source": "grader",
                    "target": "model",
                    "target_ref": shadow_model,
                    "verdict": shadow_verdict,
                    "timestamp": stamp,
                },
            ]
        records.append(
            {
                "id": f"{decision}-{index}",
                "recipe": "software-engineering",
                "decision": decision,
                "selected_model": model,
                "timestamp": stamp,
                "outcomes": outcomes,
            }
        )
    return records


def entry(proposal: dict, name: str) -> dict:
    return next(item for item in proposal["decisions"] if item["name"] == name)


def accepted(change: dict, at: datetime, change_id: str, min_answers: int = 8) -> dict:
    """A change as the Dashboard logs it when someone accepts it."""
    return {
        **change,
        "id": change_id,
        "at": at.isoformat().replace("+00:00", "Z"),
        "min_answers": min_answers,
    }


def test_moves_up_an_underpowered_decision_and_down_an_overprovisioned_one():
    records = graded(
        "implement", "local/medium", {"underpowered": 9, "failed": 1, "good_fit": 2}
    ) + graded("plan", "gateway/large", {"overprovisioned": 9, "good_fit": 1})
    proposal = dashboard.propose(config(), records, None, BALANCED, 8)
    assert proposal["status"] == "proposed"
    changes = {change["decision"]: change for change in proposal["changes"]}
    assert changes["implement"]["move"] == "up" and changes["implement"]["to"] == [
        {"model": "gateway/large", "reasoning_effort": "low"}
    ]
    assert changes["implement"]["basis"] == "graded"
    assert changes["implement"]["before"]["graded"] == 12
    assert changes["plan"]["move"] == "down" and changes["plan"]["to_rung"] == 2
    implement = entry(proposal, "implement")
    assert implement["graded"] == 12 and implement["lower_bound"] > 0.25
    assert implement["state"] == "move"
    assert "10 of 12 graded answers fell short" in implement["detail"]
    assert [item["name"] for item in proposal["decisions"]] == [
        "implement",
        "plan",
        "quick",
    ]
    assert proposal["others"] == {"moving": 1, "off_ladder": 1}


def test_a_few_unlucky_answers_move_nothing():
    records = graded("implement", "local/medium", {"underpowered": 3, "good_fit": 1})
    proposal = dashboard.propose(config(), records, None, BALANCED, 8)
    assert proposal["status"] == "not_enough_evidence" and proposal["changes"] == []
    assert "a decision needs 8" in proposal["summary"]


def test_coverage_says_what_each_decision_is_missing():
    records = [
        *graded("implement", "local/medium", {"underpowered": 3}),
        {
            "id": "quick-ungraded",
            "recipe": "software-engineering",
            "decision": "quick",
            "selected_model": "local/small",
            "timestamp": "2026-12-21T06:00:01Z",
        },
    ]
    proposal = dashboard.propose(config(), records, None, BALANCED, 8)
    implement, plan, quick = (
        entry(proposal, name) for name in ("implement", "plan", "quick")
    )
    assert (implement["graded"], implement["needed"], implement["missing"]) == (3, 8, 5)
    assert implement["state"] == "too_few"
    assert implement["reason"] == "Needs 5 more graded answers (3 of 8)."
    assert plan["state"] == "no_answers" and plan["reason"] == "No answers yet."
    assert quick["state"] == "too_few"
    assert quick["reason"] == "No graded answers yet: 1 answer, none graded."
    assert proposal["evidence"]["records"] == 4 and proposal["evidence"]["graded"] == 3


def test_the_goal_sets_how_clear_the_evidence_must_be():
    records = graded("implement", "local/medium", {"underpowered": 8, "good_fit": 12})
    for goal in ("cost_saver", "balanced"):
        proposal = dashboard.propose(config(), records, None, dashboard.GOALS[goal], 8)
        assert proposal["changes"] == []
    quality = dashboard.propose(
        config(), records, None, dashboard.GOALS["quality_first"], 8
    )
    assert [change["decision"] for change in quality["changes"]] == ["implement"]


def test_grades_count_only_at_the_starting_rung_and_never_past_the_ladder():
    escalated = graded("implement", "gateway/large", {"underpowered": 12})
    top = graded("plan", "gateway/large", {"underpowered": 12}, start=100)
    proposal = dashboard.propose(config(), escalated + top, None, BALANCED, 8)
    assert entry(proposal, "implement")["graded"] == 0
    plan = entry(proposal, "plan")
    assert plan["state"] == "highest"
    assert plan["reason"] == "Already on the highest rung: 12 of 12 fell short."
    assert proposal["changes"] == []


def test_a_recipe_without_a_ladder_is_not_tunable():
    flat = {
        "recipes": [
            {
                "name": "flat",
                "decisions": [{"name": "default", "modelRefs": [{"model": "a"}]}],
            }
        ]
    }
    proposal = dashboard.propose(flat, [], None, BALANCED, 8)
    assert proposal["status"] == "not_tunable"


def test_cli_prints_the_proposal_and_its_progress(tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config()), encoding="utf-8")
    replay = tmp_path / "replay.jsonl"
    replay.write_text(
        "\n".join(
            json.dumps(record)
            for record in graded("quick", "local/small", {"overprovisioned": 12})
        ),
        encoding="utf-8",
    )
    log = tmp_path / "log.json"
    log.write_text("[]", encoding="utf-8")
    assert (
        dashboard.main(
            [
                "propose",
                "--config",
                str(path),
                "--records",
                str(replay),
                "--log",
                str(log),
                "--goal",
                "cost_saver",
            ]
        )
        == 0
    )
    out, err = capsys.readouterr()
    proposal = json.loads(out)
    assert proposal["status"] == "no_change" and proposal["changes"] == []
    quick = entry(proposal, "quick")
    assert quick["state"] == "lowest"
    assert (
        quick["reason"] == "Already on the lowest rung: 12 of 12 were more than needed."
    )
    phases = [json.loads(line)["phase"] for line in err.splitlines()]
    assert phases == ["reading_config", "reading_replay", "weighing", "done"]
    assert dashboard.main(["check"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_a_decision_starts_where_its_first_model_is_on_a_deduplicated_ladder():
    ladder = [
        {"model": "local/gemma"},
        {"model": "local/qwen-35b", "rung": 1},
        {"model": "gateway/auto", "rung": 1},
        {"model": "local/qwen-27b", "rung": 2},
    ]
    recipe = {
        "name": "software-engineering",
        "decisions": [
            {"name": "escalate", "retention": {"move": "up"}, "modelRefs": ladder},
            {
                "name": "implement",
                "modelRefs": [{"model": "gateway/auto"}, {"model": "local/qwen-27b"}],
            },
            {"name": "titles", "modelRefs": [{"model": "free/pool"}]},
        ],
    }
    records = graded("implement", "gateway/auto", {"underpowered": 10, "good_fit": 2})
    proposal = dashboard.propose({"recipes": [recipe]}, records, None, BALANCED, 8)
    assert [item["name"] for item in proposal["decisions"]] == ["implement"]
    assert proposal["changes"][0]["from_rung"] == 1
    assert proposal["changes"][0]["to"] == [{"model": "local/qwen-27b"}]
    assert proposal["changes"][0]["rungs"] == {
        "from": ["gateway/auto", "local/qwen-35b"],
        "to": ["local/qwen-27b"],
    }
    implement = proposal["decisions"][0]
    assert implement["starts_on"] == "gateway/auto +1"
    assert implement["ends_on"] == "local/qwen-27b"


def test_the_no_reading_start_moves_with_the_decision_it_names():
    recipe = config()["recipes"][0]
    recipe["no_reading"] = {
        "action": "hold",
        "start": {"decision": "implement", "model": "local/medium"},
    }
    records = graded("implement", "local/medium", {"underpowered": 11, "good_fit": 1})
    proposal = dashboard.propose({"recipes": [recipe]}, records, None, BALANCED, 8)
    assert proposal["changes"][0]["no_reading_start"] == {
        "from": {"decision": "implement", "model": "local/medium"},
        "to": {
            "decision": "implement",
            "model": "gateway/large",
            "reasoning_effort": "low",
        },
    }


def move_up_implement() -> tuple[list[dict], dict]:
    """implement falls short on medium and moves up to large; the change as accepted at 06:10."""
    records = graded("implement", "local/medium", {"underpowered": 8, "good_fit": 1})
    proposal = dashboard.propose(three_rungs(), records, None, BALANCED, 8)
    (change,) = proposal["changes"]
    assert (change["move"], change["to"]) == ("up", [{"model": "gateway/large"}])
    return records, accepted(change, BASE + timedelta(minutes=10), "chg-1")


def test_after_a_move_only_answers_at_the_new_start_since_the_move_count():
    records, change = move_up_implement()
    # Answers large gave before the move (a session escalated to it) say nothing about the new start.
    old = graded("implement", "gateway/large", {"overprovisioned": 12}, start=50)
    after = graded(
        "implement",
        "gateway/large",
        {"good_fit": 3},
        start=100,
        at=BASE + timedelta(minutes=20),
    )
    proposal = dashboard.propose(
        three_rungs([{"model": "gateway/large"}]),
        records + old + after,
        None,
        BALANCED,
        8,
        log=[change],
    )
    implement = entry(proposal, "implement")
    assert (implement["graded"], implement["missing"]) == (3, 5)
    assert implement["state"] == "checking"
    assert implement["reason"] == (
        "It moved up; it needs 5 more graded answers at its start since then (3 of 8)."
    )
    (check,) = proposal["checks"]
    assert check["state"] == "waiting" and check["missing"] == 5
    assert check["summary"] == "Waiting for 5 more graded answers (3 of 8)."
    assert proposal["changes"] == []


def test_the_check_looks_at_fixed_counts_and_passes():
    records, change = move_up_implement()
    later = BASE + timedelta(minutes=20)
    states = []
    for count in (7, 8, 15, 16, 24):
        after = graded(
            "implement", "gateway/large", ["good_fit"] * count, start=100, at=later
        )
        proposal = dashboard.propose(
            three_rungs([{"model": "gateway/large"}]),
            records + after,
            None,
            BALANCED,
            8,
            log=[change],
        )
        (check,) = proposal["checks"]
        states.append((check["state"], check["look"]))
    assert states == [
        ("waiting", 0),
        ("holding", 1),
        ("holding", 1),
        ("holding", 2),
        ("passed", 3),
    ]
    assert check["summary"] == (
        "Passed after 24 answers: 0 of 24 fell short after the move, against 8 of 9 before."
    )


def test_a_move_that_made_answers_worse_proposes_its_revert():
    records = graded(
        "implement", "local/medium", {"overprovisioned": 10, "good_fit": 2}
    )
    proposal = dashboard.propose(three_rungs(), records, None, BALANCED, 8)
    (change,) = proposal["changes"]
    assert (change["move"], change["to"]) == ("down", [{"model": "local/small"}])
    assert change["no_reading_start"]["to"] == {
        "decision": "implement",
        "model": "local/small",
    }
    log = [accepted(change, BASE + timedelta(minutes=10), "chg-down")]
    worse = graded(
        "implement",
        "local/small",
        {"underpowered": 6, "failed": 1, "good_fit": 1},
        start=100,
        at=BASE + timedelta(minutes=20),
    )
    moved = three_rungs([{"model": "local/small"}])
    moved["recipes"][0]["no_reading"]["start"] = {
        "decision": "implement",
        "model": "local/small",
    }
    proposal = dashboard.propose(moved, records + worse, None, BALANCED, 8, log=log)
    assert proposal["status"] == "proposed"
    (revert,) = proposal["changes"]
    assert revert["kind"] == "revert" and revert["reverts"] == "chg-down"
    assert (revert["move"], revert["from_rung"], revert["to_rung"]) == ("up", 0, 1)
    assert revert["to"] == [{"model": "local/medium"}]
    assert revert["no_reading_start"] == {
        "from": {"decision": "implement", "model": "local/small"},
        "to": {"decision": "implement", "model": "local/medium"},
    }
    (check,) = proposal["checks"]
    assert check["state"] == "worse" and check["difference"]["low"] > 0
    assert check["summary"].startswith(
        "Worse: 7 of 8 fell short after the move, against 0 of 12 before"
    )
    assert entry(proposal, "implement")["state"] == "revert"
    assert proposal["summary"] == "Revert implement's move."


def test_a_rejected_change_comes_back_only_on_new_answers():
    records = graded(
        "implement", "local/medium", {"overprovisioned": 10, "good_fit": 2}
    )
    (change,) = dashboard.propose(three_rungs(), records, None, BALANCED, 8)["changes"]
    worse = graded(
        "implement",
        "local/small",
        {"underpowered": 8},
        start=100,
        at=BASE + timedelta(minutes=20),
    )
    moved = three_rungs([{"model": "local/small"}])
    log = [accepted(change, BASE + timedelta(minutes=10), "chg-down")]
    (revert,) = dashboard.propose(moved, records + worse, None, BALANCED, 8, log=log)[
        "changes"
    ]
    # Rejecting the revert keeps the move, closes its check, and holds the same move back.
    log = [
        {**log[0], "closed": "kept"},
        {**accepted(revert, BASE + timedelta(minutes=30), "rej-1"), "rejected": True},
    ]
    proposal = dashboard.propose(moved, records + worse, None, BALANCED, 8, log=log)
    (check,) = proposal["checks"]
    assert check["state"] == "kept" and proposal["changes"] == []
    implement = entry(proposal, "implement")
    assert implement["state"] == "rejected"
    assert implement["reason"] == (
        "Rejected; it's proposed again only after 8 more graded answers (0 of 8)."
    )
    newer = graded(
        "implement",
        "local/small",
        {"underpowered": 8},
        start=200,
        at=BASE + timedelta(minutes=40),
    )
    proposal = dashboard.propose(
        moved, records + worse + newer, None, BALANCED, 8, log=log
    )
    assert [(c["kind"], c["move"]) for c in proposal["changes"]] == [("move", "up")]


def test_a_change_made_by_hand_supersedes_the_check():
    records, change = move_up_implement()
    proposal = dashboard.propose(
        three_rungs([{"model": "local/small"}]),
        records,
        None,
        BALANCED,
        8,
        log=[change],
    )
    (check,) = proposal["checks"]
    assert check["state"] == "superseded"


def test_it_never_moves_back_down_on_the_evidence_that_moved_it_up():
    records, change = move_up_implement()
    more = graded(
        "implement",
        "gateway/large",
        {"overprovisioned": 10, "good_fit": 2},
        start=100,
        at=BASE + timedelta(minutes=20),
    )
    proposal = dashboard.propose(
        three_rungs([{"model": "gateway/large"}]),
        records + more,
        None,
        BALANCED,
        8,
        log=[change],
    )
    implement = entry(proposal, "implement")
    assert implement["state"] == "held" and proposal["changes"] == []
    assert implement["reason"] == (
        "Held: it moved up from rung 2 because answers fell short there; going back needs shadow answers "
        "that show rung 2 does well (0 of 8 graded)."
    )
    # Without the log, the same answers would move it straight back down.
    naive = dashboard.propose(
        three_rungs([{"model": "gateway/large"}]), more, None, BALANCED, 8
    )
    assert [c["move"] for c in naive["changes"]] == ["down"]


def test_shadow_answers_on_the_rung_left_can_lift_the_hold_once():
    records, change = move_up_implement()
    more = graded(
        "implement",
        "gateway/large",
        {"overprovisioned": 10, "good_fit": 3},
        start=100,
        at=BASE + timedelta(minutes=20),
        shadow={"local/medium": "good_fit"},
    )
    proposal = dashboard.propose(
        three_rungs([{"model": "gateway/large"}]),
        records + more,
        None,
        BALANCED,
        8,
        log=[change],
    )
    (down,) = proposal["changes"]
    assert (down["move"], down["basis"]) == ("down", "both")
    detail = entry(proposal, "implement")["detail"]
    assert "13 of 13 shadow answers to the same requests were good" in detail


def test_a_decision_that_fell_short_twice_on_a_rung_stays_off_it():
    first = accepted(
        {
            "decision": "implement",
            "kind": "move",
            "move": "up",
            "from_rung": 1,
            "to_rung": 2,
            "from": [{"model": "local/medium"}],
            "to": [{"model": "gateway/large"}],
            "rungs": {"from": ["local/medium"], "to": ["gateway/large"]},
            "before": {"graded": 9, "underpowered": 8, "good_fit": 1},
        },
        BASE,
        "chg-1",
    )
    second = {
        **first,
        "id": "chg-3",
        "at": (BASE + timedelta(hours=2)).isoformat().replace("+00:00", "Z"),
    }
    back_down = {
        **first,
        "id": "chg-2",
        "move": "down",
        "from_rung": 2,
        "to_rung": 1,
        "from": [{"model": "gateway/large"}],
        "to": [{"model": "local/medium"}],
        "rungs": {"from": ["gateway/large"], "to": ["local/medium"]},
        "at": (BASE + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
    }
    more = graded(
        "implement",
        "gateway/large",
        {"overprovisioned": 14, "good_fit": 2},
        start=100,
        at=BASE + timedelta(hours=3),
        shadow={"local/medium": "good_fit"},
    )
    proposal = dashboard.propose(
        three_rungs([{"model": "gateway/large"}]),
        more,
        None,
        BALANCED,
        8,
        log=[first, back_down, second],
    )
    implement = entry(proposal, "implement")
    assert implement["state"] == "held" and proposal["changes"] == []
    assert implement["reason"] == (
        "Held: it moved up from rung 2 because answers fell short there, more than once, so it doesn't go back."
    )


def test_a_reverted_move_is_not_proposed_again():
    quality = dashboard.GOALS["quality_first"]
    records = graded("implement", "local/medium", {"underpowered": 5, "good_fit": 7})
    (change,) = dashboard.propose(three_rungs(), records, None, quality, 8)["changes"]
    assert change["move"] == "up"
    change = accepted(change, BASE + timedelta(minutes=10), "chg-1")
    worse = graded(
        "implement",
        "gateway/large",
        {"failed": 8},
        start=100,
        at=BASE + timedelta(minutes=20),
    )
    proposal = dashboard.propose(
        three_rungs([{"model": "gateway/large"}]),
        records + worse,
        None,
        quality,
        8,
        log=[change],
    )
    (revert,) = proposal["changes"]
    assert (revert["kind"], revert["move"]) == ("revert", "down")
    log = [change, accepted(revert, BASE + timedelta(minutes=30), "chg-2")]
    again = graded(
        "implement",
        "local/medium",
        {"underpowered": 8, "good_fit": 1},
        start=200,
        at=BASE + timedelta(minutes=40),
    )
    proposal = dashboard.propose(
        three_rungs(), records + worse + again, None, quality, 8, log=log
    )
    implement = entry(proposal, "implement")
    assert implement["state"] == "held" and proposal["changes"] == []
    assert implement["reason"] == (
        "Held: a move to rung 3 was reverted because its answers got worse."
    )


def simulate(world: dict, rounds: int, shadow_world: dict | None = None) -> list[dict]:
    """Runs the loop the way the Dashboard does: each round brings 16 graded answers at the decision's
    current start (and, with shadow answers on, the rung below's grade of each), then a run, and every
    proposed change is accepted. Returns the accepted changes."""
    ladder = ["local/small", "local/medium", "gateway/large"]
    start, log, records = [{"model": "local/medium"}], [], []
    for index in range(rounds):
        at = BASE + timedelta(hours=index)
        rung = ladder.index(start[0]["model"])
        shadow = None
        if shadow_world and rung > 0:
            below = ladder[rung - 1]
            shadow = {below: shadow_world[rung - 1]}
        records += graded(
            "implement",
            start[0]["model"],
            [world[rung][i % len(world[rung])] for i in range(16)],
            start=index * 100,
            at=at,
            shadow=shadow,
        )
        proposal = dashboard.propose(
            three_rungs(start),
            records,
            None,
            BALANCED,
            8,
            log=log,
            now=at + timedelta(minutes=30),
        )
        for change in proposal["changes"]:
            log.append(accepted(change, at + timedelta(minutes=30), f"chg-{len(log)}"))
            start = change["to"]
    return log


def test_it_cant_oscillate_when_one_rung_falls_short_and_the_next_is_more_than_needed():
    world = {
        0: ["underpowered"] * 8 + ["good_fit"] * 2,
        1: ["underpowered"] * 6 + ["good_fit"] * 4,
        2: ["overprovisioned"] * 7 + ["good_fit"] * 3,
    }
    log = simulate(world, 12)
    assert [(change["kind"], change["move"]) for change in log] == [("move", "up")]


def test_it_settles_when_graders_and_shadow_answers_disagree_about_a_rung():
    world = {
        0: ["underpowered"] * 8 + ["good_fit"] * 2,
        1: ["underpowered"] * 6 + ["good_fit"] * 4,
        2: ["overprovisioned"] * 7 + ["good_fit"] * 3,
    }
    # Shadow answers on medium look good, but medium's served answers keep falling short.
    log = simulate(world, 12, shadow_world={0: "underpowered", 1: "good_fit"})
    assert [(change["kind"], change["move"]) for change in log] == [
        ("move", "up"),
        ("move", "down"),
        ("revert", "up"),
    ]
    assert log[-1]["at"] < (BASE + timedelta(hours=4)).isoformat()


def test_shadow_answers_measure_a_move_down_and_can_block_one():
    good_below = graded(
        "implement",
        "local/medium",
        {"good_fit": 14},
        shadow={"local/small": "good_fit"},
    )
    proposal = dashboard.propose(three_rungs(), good_below, None, BALANCED, 8)
    (change,) = proposal["changes"]
    assert (change["move"], change["basis"]) == ("down", "shadow")
    implement = entry(proposal, "implement")
    assert (
        implement["shadow"]["graded"] == 14 and implement["shadow"]["short_high"] < 0.25
    )
    assert "rate" not in implement
    assert proposal["evidence"]["shadow_graded"] == 14

    short_below = graded(
        "implement",
        "local/medium",
        {"overprovisioned": 12, "good_fit": 2},
        shadow={"local/small": "underpowered"},
    )
    proposal = dashboard.propose(three_rungs(), short_below, None, BALANCED, 8)
    assert proposal["changes"] == []
    implement = entry(proposal, "implement")
    assert implement["state"] == "shadow_short"
    assert implement["reason"] == "Shadow answers fall short on the rung below."
    assert implement["detail"].startswith(
        "12 of 14 graded answers were more than needed"
    )


def test_only_graded_shadow_answers_that_completed_count():
    records = graded(
        "implement",
        "local/medium",
        {"good_fit": 14},
        shadow={"local/small": "good_fit"},
    )
    for record in records:
        # Shadow dispatch's own "failed" is a call that didn't complete, not a grade.
        record["outcomes"] = [
            (
                {**outcome, "verdict": "failed"}
                if outcome["source"] == "shadow_dispatch"
                else outcome
            )
            for outcome in record["outcomes"]
        ]
    found = dashboard.observations(records)
    assert {item.kind for item in found} == {"served"}
    assert all(item.verdict == "good_fit" for item in found)


def test_a_decisions_shadow_follows_its_move_and_the_plan_skips_the_lowest_rung():
    shadowed = three_rungs()
    implement = shadowed["recipes"][0]["decisions"][1]
    implement["plugins"] = [
        {
            "type": "router_replay",
            "configuration": {"enabled": True, "shadow": {"models": ["local/small"]}},
        }
    ]
    records = graded("implement", "local/medium", {"underpowered": 9})
    (change,) = dashboard.propose(shadowed, records, None, BALANCED, 8)["changes"]
    assert change["shadow"] == {"from": ["local/small"], "to": ["local/medium"]}
    assert dashboard.shadow_plan(shadowed, None)["plan"] == [
        {"decision": "implement", "rung": 0, "model": "local/small"}
    ]
    low = three_rungs([{"model": "local/small"}])
    assert dashboard.shadow_plan(low, None) == {
        "recipe": "software-engineering",
        "plan": [],
        "skipped": [{"decision": "implement", "rung": 0}],
    }


def test_shadow_spend_counts_today_only():
    today = graded(
        "implement",
        "local/medium",
        {"good_fit": 3},
        at=BASE,
        shadow={"local/small": "good_fit"},
    )
    yesterday = graded(
        "implement",
        "local/medium",
        {"good_fit": 2},
        start=50,
        at=BASE - timedelta(days=1),
        shadow={"local/small": "good_fit"},
    )
    refused = graded("implement", "local/medium", {"good_fit": 1}, start=90, at=BASE)
    refused[0]["outcomes"].append(
        {
            "source": "shadow_dispatch",
            "target": "model",
            "target_ref": "local/small",
            "verdict": "failed",
            "reason": "shadow_budget_exhausted",
            "timestamp": "2026-12-21T06:00:05Z",
        }
    )
    spend = dashboard.shadow_spend(
        today + yesterday + refused, BASE + timedelta(hours=1)
    )
    assert spend == {
        "today": 0.03,
        "currency": "USD",
        "answers": 3,
        "refused": 1,
        "since": "2026-12-21T00:00:00Z",
    }


def test_go_timestamps_with_nanoseconds_parse():
    parsed = dashboard.parse_time("2026-12-21T06:45:23.204413565Z")
    assert parsed == datetime(2026, 12, 21, 6, 45, 23, 204413, tzinfo=timezone.utc)
    assert dashboard.parse_time("not a time") is None
