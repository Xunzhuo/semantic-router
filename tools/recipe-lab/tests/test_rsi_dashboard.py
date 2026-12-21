"""The Dashboard's RSI moves a decision's starting rung only on clear graded evidence."""

import json

import yaml
from recipe_lab.rsi import dashboard

LADDER = [
    {"model": "local/small"},
    {"model": "local/medium", "rung": 1, "reasoning_effort": "high"},
    {"model": "gateway/large", "rung": 2, "reasoning_effort": "low"},
    {"model": "gateway/large", "rung": 3, "reasoning_effort": "high"},
]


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


def graded(
    decision: str, model: str, verdicts: dict[str, int], start: int = 0
) -> list[dict]:
    records = []
    for verdict, count in verdicts.items():
        for _ in range(count):
            index = start + len(records)
            records.append(
                {
                    "id": f"{decision}-{index}",
                    "recipe": "software-engineering",
                    "decision": decision,
                    "selected_model": model,
                    "timestamp": f"2026-12-21T05:{index:02d}:00Z",
                    "outcomes": [
                        {"target": "model", "target_ref": model, "verdict": verdict}
                    ],
                }
            )
    return records


def test_moves_up_an_underpowered_decision_and_down_an_overprovisioned_one():
    records = graded(
        "implement", "local/medium", {"underpowered": 9, "failed": 1, "good_fit": 2}
    ) + graded("plan", "gateway/large", {"overprovisioned": 9, "good_fit": 1})
    proposal = dashboard.propose(
        config(), records, None, dashboard.GOALS["balanced"], 8
    )
    assert proposal["status"] == "proposed"
    changes = {change["decision"]: change for change in proposal["changes"]}
    assert changes["implement"]["move"] == "up" and changes["implement"]["to"] == [
        {"model": "gateway/large", "reasoning_effort": "low"}
    ]
    assert changes["plan"]["move"] == "down" and changes["plan"]["to_rung"] == 2
    implement = next(
        entry for entry in proposal["decisions"] if entry["name"] == "implement"
    )
    assert implement["graded"] == 12 and implement["lower_bound"] > 0.25
    assert "10 of 12 graded answers were underpowered or failed" in implement["reason"]
    assert [entry["name"] for entry in proposal["decisions"]] == [
        "implement",
        "plan",
        "quick",
    ]


def test_a_few_unlucky_answers_move_nothing():
    records = graded("implement", "local/medium", {"underpowered": 3, "good_fit": 1})
    proposal = dashboard.propose(
        config(), records, None, dashboard.GOALS["balanced"], 8
    )
    assert proposal["status"] == "not_enough_evidence" and proposal["changes"] == []
    assert "a decision needs 8" in proposal["summary"]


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
    proposal = dashboard.propose(
        config(), escalated + top, None, dashboard.GOALS["balanced"], 8
    )
    implement = next(
        entry for entry in proposal["decisions"] if entry["name"] == "implement"
    )
    assert implement["graded"] == 0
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
    proposal = dashboard.propose(flat, [], None, dashboard.GOALS["balanced"], 8)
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
    assert (
        dashboard.main(
            [
                "propose",
                "--config",
                str(path),
                "--records",
                str(replay),
                "--goal",
                "cost_saver",
            ]
        )
        == 0
    )
    out, err = capsys.readouterr()
    proposal = json.loads(out)
    assert proposal["status"] == "no_change" and proposal["changes"] == []
    quick = next(entry for entry in proposal["decisions"] if entry["name"] == "quick")
    assert quick["reason"].endswith(
        "but it already starts on the ladder's lowest rung."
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
    proposal = dashboard.propose(
        {"recipes": [recipe]}, records, None, dashboard.GOALS["balanced"], 8
    )
    assert [entry["name"] for entry in proposal["decisions"]] == ["implement"]
    assert proposal["changes"][0]["from_rung"] == 1
    assert proposal["changes"][0]["to"] == [{"model": "local/qwen-27b"}]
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
    proposal = dashboard.propose(
        {"recipes": [recipe]}, records, None, dashboard.GOALS["balanced"], 8
    )
    assert proposal["changes"][0]["no_reading_start"] == {
        "from": {"decision": "implement", "model": "local/medium"},
        "to": {
            "decision": "implement",
            "model": "gateway/large",
            "reasoning_effort": "low",
        },
    }
