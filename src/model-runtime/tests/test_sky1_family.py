"""Sky-1 (schema sky1-decision-v0.x): questions from the schema, the rendering training used, the readouts."""

from __future__ import annotations

import json

import pytest
import torch

from vllm_srun.errors import QuestionError
from vllm_srun.families.sky1.readout import PointHead, code_answer, point_answer
from vllm_srun.families.sky1.render import markers, messages, user_text
from vllm_srun.families.sky1.schema import Schema, state_text

DOC = {
    "schema": "sky1-decision-v0.2",
    "format": {"rendering": {"system": "You are a decision engine for a computer agent."}},
    "questions": {
        "state": {"type": "choice", "instructions": "What should the agent do now?",
                  "criteria": {"act": "carry out the next step", "wait": "the screen is still changing"}},
        "directed": {"type": "noul", "instructions": "Was it said to the agent?"},
        "target": {"type": "choice", "instructions": "Which element?", "criteria_from": "state.text_fields.elements"},
        "point": {"type": "point", "instructions": "Where should the action land on the screenshot?"},
        "scroll": {"type": "score", "instructions": "How far?", "levels": ["-1", "0", "1"]},
    },
}  # fmt: skip


def test_questions_take_their_options_from_the_schema_or_the_request():
    schema = Schema(DOC)
    assert schema.question("state").options == ("act", "wait")
    assert schema.question("directed").options == ("no", "yes")
    assert schema.question("scroll").options == ("-1", "0", "1")
    assert schema.question("target", ["7", "9", "none"]).options == ("7", "9", "none")
    assert schema.question("point").options == ()
    for bad in (lambda: schema.question("target"), lambda: schema.question("state", ["a", "b"]),
                lambda: schema.question("point", ["a", "b"]), lambda: schema.question("nope")):  # fmt: skip
        with pytest.raises(QuestionError):
            bad()
    with pytest.raises(ValueError):
        Schema({**DOC, "schema": "d3-code-readout-v1"})


def test_the_state_and_the_questions_render_as_training_rendered_them():
    state = state_text(
        {
            "os": "windows",
            "task": "Sum column B",
            "subgoal": 'Click "Data"',
            "recent_actions": ['open_app("excel")'],
            "elements": ['[7] button "Data" (10, 20, 30, 40)'],
            "apps": ["excel", "notepad"],
        }
    )
    assert state == (
        'OS: Windows\nTask: Sum column B\nSubgoal: Click "Data"\nRecent actions:\n1. open_app("excel")\n'
        'Elements:\n[7] button "Data" (10, 20, 30, 40)\nApps: excel, notepad'
    )
    assert (
        state_text({"os": "linux", "task": "t"})
        == "OS: Linux\nTask: t\nRecent actions: none"
    )
    schema = Schema(DOC)
    qs = [schema.question("state"), schema.question("point")]
    assert user_text("S", qs, ["A", "B"]) == (
        "State:\nS\n\nQuestions:\nstate: What should the agent do now?\nA: act - carry out the next step\n"
        "B: wait - the screen is still changing\n\npoint: Where should the action land on the screenshot?\n\n"
        "Answer each question on its own line: its name, then its answer."
    )
    assert markers(qs) == "state:\npoint:"
    msgs = messages(schema.system, "S", qs, ["A", "B"], crop=False, audio=True)
    assert [c["type"] for c in msgs[1]["content"]] == ["image", "audio", "text"]


def test_a_code_question_reads_its_first_n_codes():
    q = Schema(DOC).question("state")
    logits = torch.tensor(
        [0.0, 2.0, 9.0] + [0.0] * 252
    )  # code C is not an option of a 2-option question
    answer = code_answer(logits, q, ["A", "B", "C"])
    assert (
        answer["key"] == "wait"
        and answer["code"] == "B"
        and answer["top"][0][0] == "wait"
    )
    assert (
        abs(answer["p"] - float(torch.softmax(torch.tensor([0.0, 2.0]), -1)[1])) < 1e-6
    )


def test_a_point_is_the_best_patch_plus_its_offset():
    probs = torch.zeros(6)
    probs[4] = 0.7  # row 1, column 1 of a 2 x 3 grid
    answer = point_answer(probs, 4, torch.tensor([0.5, 0.25]), (2, 3), (1200, 800))
    assert answer == {
        "x": 600.0,
        "y": 500.0,
        "grid_x": 500.0,
        "grid_y": 625.0,
        "confidence": 0.7,
    }
    with pytest.raises(ValueError):
        point_answer(probs, 4, torch.tensor([0.5, 0.5]), (3, 3), (1200, 800))


def test_the_point_head_scores_every_image_token():
    torch.manual_seed(0)
    head = PointHead(hidden=8, dim=4)
    image = torch.randn(6, 8)
    with torch.no_grad():
        head.k.weight.copy_(torch.eye(4, 8))
        head.q.weight.copy_(torch.eye(4, 8))
        probs, best, off = head.locate(image[2] * 5, image)
    assert probs.shape == (6,) and abs(float(probs.sum()) - 1) < 1e-5
    assert (
        best == int(probs.argmax())
        and off.shape == (2,)
        and bool(((off >= 0) & (off < 1)).all())
    )


# ---------------------------------------------------------------------------------------------------------------
# A tiny package served on /v1/systemone


@pytest.fixture(scope="module")
def sky1_package(tmp_path_factory):
    from vllm_srun.testing.sky1 import write_fixture

    return write_fixture(tmp_path_factory.mktemp("sky1") / "pkg", seed=5)


@pytest.fixture(scope="module")
def sky1_client(sky1_package):
    from starlette.testclient import TestClient

    from tests.conftest import start_runtime
    from vllm_srun.api.app import create_app

    runtime = start_runtime(sky1_package)
    yield runtime, TestClient(create_app(runtime))
    runtime.stop()


def _step(screenshot, **extra):
    return {
        "schema": "sky1-decision-v0.2",
        "media": {"screenshot": screenshot},
        "state": {
            "os": "windows",
            "task": "Open the data menu",
            "subgoal": 'Click "Data"',
            "recent_actions": ['open_app("excel")'],
            "elements": [
                '[7] button "Data" (10, 20, 30, 40)',
                '[9] button "View" (50, 20, 30, 40)',
            ],
        },
        "questions": [
            {"name": "state"},
            {"name": "action"},
            {"name": "target", "options": ["7", "9", "none"]},
            {"name": "point"},
        ],
        **extra,
    }


def test_the_package_is_verified_and_hashed_as_training_wrote_it(
    sky1_package, tmp_path, monkeypatch
):
    import shutil

    from vllm_srun.errors import PackageError
    from vllm_srun.families.sky1 import package as pkg

    details = pkg.verify(sky1_package)
    assert (details.text_prefix, details.vision_prefix) == (
        "model.language_model.",
        "model.visual.",
    )
    assert details.max_pixels == 262_144 and details.point_dim == 8
    monkeypatch.setenv(
        "VLLM_SRUN_SKY1_MAX_PIXELS", "3686400"
    )  # dynamic resolution, set by the operator
    assert details.max_pixels == 3_686_400
    assert set(details.parameters) == {"text", "vision", "readout", "point_head"}
    assert "lm_head.weight" not in str(details.parameters)
    assert pkg.is_package(sky1_package)
    copy = tmp_path / "copy"
    shutil.copytree(sky1_package, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    config["max_pixels"] = 1_024_000
    (copy / "decision_config.json").write_text(json.dumps(config))
    assert pkg.verify(copy).model_sha256 != details.model_sha256
    (copy / "sky1_decision_v0.json").write_text(
        json.dumps({"schema": "sky1-decision-v0.1"})
    )
    with pytest.raises(PackageError, match="trained on"):
        pkg.verify(copy)


def test_a_step_is_answered_in_one_pass_with_codes_and_a_point(sky1_client, png_url):
    _, client = sky1_client
    screenshot = png_url(400, 300, 1)
    response = client.post("/v1/systemone", json=_step(screenshot.split(",", 1)[1]))
    assert response.status_code == 200, response.text
    body = response.json()
    answers = body["answers"]
    assert list(answers) == ["state", "action", "target", "point"]
    assert (
        answers["state"]["key"] in ("act", "wait", "done")
        and 0 < answers["state"]["p"] <= 1
    )
    assert answers["target"]["key"] in ("7", "9", "none")
    assert [k for k, _ in answers["action"]["top"]] and answers["action"]["code"] in (
        "A",
        "B",
        "C",
    )
    point = answers["point"]
    assert 0 <= point["x"] <= 400 and 0 <= point["y"] <= 300
    assert (
        0 <= point["grid_x"] <= 1000
        and 0 <= point["grid_y"] <= 1000
        and 0 < point["confidence"] <= 1
    )
    assert body["usage"]["output_tokens"] == 0 and body["usage"]["input_tokens"] > 64
    again = client.post("/v1/systemone", json=_step(screenshot)).json()["answers"]
    assert (
        again == answers
    )  # a data URL reads as the bare base64 does, and a step answers alike twice
    other = client.post("/v1/systemone", json=_step(png_url(400, 300, 2))).json()[
        "answers"
    ]
    assert other["point"] != point or other["state"]["p"] != answers["state"]["p"]


def test_the_request_renders_as_training_rendered_it(sky1_client, png_url):
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    from vllm_srun.api.schemas import sky1

    body = sky1(_step(png_url(400, 300, 1)))
    plan = model.plan_surface(
        "decisions", SurfaceRequest("decisions", body, None, False, 0.0)
    )
    item = plan.items[0]
    text = model.tokenizer.decode(item.ids, skip_special_tokens=False)
    assert text.startswith(
        "<|im_start|>system\nYou are a decision engine for a computer agent."
    )
    assert "<|im_start|>user\n<|vision_start|><|image_pad|>" in text
    assert text.endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\nstate:\naction:\ntarget:\npoint:"
    )
    assert (
        "C: none\n\npoint: Where should the action land on the screenshot?\n\nAnswer each question"
        in text
    )
    assert [item.ids[at] for at in item.markers] == [model.colon] * 4 and item.markers[
        -1
    ] == len(item.ids) - 1
    rows, cols = item.grid
    assert item.ids.count(model.image_token) == rows * cols == item.image.tokens
    assert item.ids[item.image_start : item.image_start + rows * cols] == [
        model.image_token
    ] * (rows * cols)
    # the screenshot is resized as training resized it (train/sft.py smart_resize: factor 32 within the
    # package's 262,144 pixels): 400 x 300 is read at 384 x 288, 12 x 9 image tokens
    assert item.image.grid == (1, 18, 24) and item.grid == (9, 12)


@pytest.mark.parametrize(
    "change, status, message",
    [
        ({"schema": "sky1-decision-v0.1"}, 400, "reads 'sky1-decision-v0.2' requests"),
        ({"media": {"screenshot": "x", "audio": "AAAA"}}, 400, "media.audio"),
        ({"media": {"screenshot": "x", "crop": "AAAA"}}, 400, "media.crop"),
        ({"prompt": "hi"}, 400, "unknown request fields"),
        ({"questions": [{"name": "nope"}]}, 400, "no question"),
        ({"questions": [{"name": "state"}, {"name": "state"}]}, 400, "asked twice"),
        ({"questions": [{"name": "target"}]}, 400, "supplies this question's options"),
    ],
)
def test_malformed_requests_are_refused(sky1_client, png_url, change, status, message):
    _, client = sky1_client
    body = _step(png_url(64, 64, 3)) | change
    if "media" in change:
        body["media"]["screenshot"] = png_url(64, 64, 3)
    response = client.post("/v1/systemone", json=body)
    assert response.status_code == status and message in response.text, response.text


def test_sky1_requests_and_answers_match_the_contract(sky1_client, png_url):
    from tests.test_api_contract import check

    _, client = sky1_client
    request = _step(png_url(400, 300, 1))
    check("Sky1DecisionRequest", request)
    body = client.post("/v1/systemone", json=request).json()
    check("Sky1DecisionResponse", body)


def test_the_processor_keeps_the_screenshot_budget_of_the_package(sky1_client, png_url):
    # the shared processor capped every screenshot at 1,638,400 pixels after the family's own resize, so a 3.7 MP
    # budget was read at about 1.6 MP; it now keeps the family's budget
    from vllm_srun.api.schemas import sky1
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    assert model.settings.max_pixels == model.max_pixels
    body = sky1(_step(png_url(640, 400, 1)))
    item = model.plan_surface(
        "decisions", SurfaceRequest("decisions", body, None, False, 0.0)
    ).items[0]
    rows, cols = item.grid
    assert rows * cols * 4 * 16 * 16 <= model.max_pixels


def test_a_text_first_package_puts_the_state_before_the_screenshot(
    sky1_package, sky1_client, png_url, tmp_path
):
    # stage B's hedge (the user's 14:40 decision): half its requests text-first; decision_config says which layout
    import shutil

    from vllm_srun.api.schemas import sky1
    from vllm_srun.errors import PackageError
    from vllm_srun.families.sky1 import package as pkg
    from vllm_srun.plugins.base import SurfaceRequest

    copy = tmp_path / "text-first"
    shutil.copytree(sky1_package, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    config["layout"] = "text_first"
    (copy / "decision_config.json").write_text(json.dumps(config))
    assert pkg.verify(copy).text_first and not pkg.verify(sky1_package).text_first
    config["layout"] = "sideways"
    (copy / "decision_config.json").write_text(json.dumps(config))
    with pytest.raises(PackageError, match="layout"):
        pkg.verify(copy)

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    model.text_first = True
    try:
        body = sky1(_step(png_url(400, 300, 1)))
        item = model.plan_surface(
            "decisions", SurfaceRequest("decisions", body, None, False, 0.0)
        ).items[0]
    finally:
        model.text_first = False
    text = model.tokenizer.decode(item.ids, skip_special_tokens=False)
    user = text.split("<|im_start|>user\n", 1)[1]
    assert user.startswith("State:\n") and "<|vision_end|>Questions:\n" in user
    assert (
        user.index("State:") < user.index("<|vision_start|>") < user.index("Questions:")
    )
    rows, cols = item.grid
    assert item.ids.count(model.image_token) == rows * cols == item.image.tokens
    assert [item.ids[at] for at in item.markers] == [model.colon] * len(item.markers)
