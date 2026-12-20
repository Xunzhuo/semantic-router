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
        ({"options": {"one_pass": "yes"}}, 400, "options.one_pass must be a boolean"),
        ({"options": {"speculate": 1}}, 400, "options.speculate must be a boolean"),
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


def test_a_package_can_answer_points_with_the_second_head(
    sky1_package, sky1_client, png_url, tmp_path
):
    # stage B's second point head (training's decision.head.PointHeadV2, saved in head_v2/), chosen by the package's
    # point_readout; the runtime's head reads exactly as the training class does
    import math
    import shutil

    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from vllm_srun.api.schemas import sky1
    from vllm_srun.errors import PackageError
    from vllm_srun.families.sky1 import package as pkg
    from vllm_srun.families.sky1.readout import PointHeadV2, load_point_head_v2
    from vllm_srun.plugins.base import SurfaceRequest

    details = pkg.verify(sky1_package)
    hidden = int(details.config["text_config"]["hidden_size"])
    cfg = {
        "class": "decision.head.PointHeadV2",
        "dim": 8,
        "width": 32,
        "heads": 4,
        "freqs": 4,
    }
    torch.manual_seed(0)
    head = PointHeadV2(hidden, 8, 32, 4, 4)
    copy = tmp_path / "head-v2"
    shutil.copytree(sky1_package, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    config["point_readout"] = "head_v2"
    (copy / "decision_config.json").write_text(json.dumps(config))
    with pytest.raises(PackageError, match="head_v2"):
        pkg.verify(copy)  # named, but its files are missing
    (copy / "head_v2").mkdir()
    save_file(
        {k: v.contiguous() for k, v in head.state_dict().items()},
        str(copy / "head_v2" / "point_head.safetensors"),
    )
    (copy / "head_v2" / "config.json").write_text(json.dumps(cfg))
    second = pkg.verify(copy)
    assert (
        second.point_readout == "head_v2"
        and second.model_sha256 != details.model_sha256
    )

    # the runtime's locate against training's encode + offset (decision/head.py), on the same weights
    loaded = load_point_head_v2(head.state_dict(), hidden, cfg)
    marker, image, rows, cols = torch.randn(hidden), torch.randn(6, hidden), 2, 3
    probs, best, off = loaded.locate(marker, image, (rows, cols))
    x = head.inp(torch.cat([marker[None], image]))
    x = torch.cat([x[:1], x[1:] + head.where(head._grid(rows, cols, x))])[None]
    n, w = x.shape[1], x.shape[2]
    q, k, v = head.qkv(head.norm1(x)).view(1, n, 3, 4, w // 4).permute(2, 0, 3, 1, 4)
    x = x + head.proj(
        F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, n, w)
    )
    x = head.norm3(x + head.mlp(head.norm2(x)))[0]
    ref = F.softmax((head.k(x[1:]) @ head.q(x[0])).float() / math.sqrt(8), -1)
    assert torch.allclose(probs, ref, atol=1e-6) and best == int(ref.argmax())
    assert off.shape == (2,) and bool(((off >= 0) & (off < 1)).all())

    # and a step request answers its point with it
    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    model.head2 = loaded.to(next(model.head.parameters()).device)
    try:
        body = sky1(_step(png_url(400, 300, 1)))
        plan = model.plan_surface(
            "decisions", SurfaceRequest("decisions", body, None, False, 0.0)
        )
        assert (
            plan.items[0].grid[0] * plan.items[0].grid[1] == plan.items[0].image.tokens
        )
        values = model.run(plan.items)[0]
        assert (
            values is not None and len(values["point"]) == 3
        )  # the second head's point is answered
    finally:
        model.head2 = None


def test_a_package_trained_with_bins_answers_point_x_and_point_y(
    sky1_package, sky1_client, png_url, tmp_path
):
    # (f), coordinator 15:06: point_x / point_y as 250 bins of 4 on the 0..1000 grid, read as codes in the same pass
    import shutil

    from vllm_srun.api.schemas import sky1
    from vllm_srun.errors import PackageError
    from vllm_srun.families.sky1 import package as pkg
    from vllm_srun.families.sky1.readout import bins_answer
    from vllm_srun.families.sky1.schema import BIN_COUNT, BIN_TEXT, Schema
    from vllm_srun.plugins.base import SurfaceRequest

    copy = tmp_path / "bins"
    shutil.copytree(sky1_package, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    config["trained"] = {
        "layouts": ["image_first", "text_first"],
        "readouts": ["head", "bins"],
        "future": 1,
    }
    (copy / "decision_config.json").write_text(json.dumps(config))
    details = pkg.verify(copy)
    assert details.trains("bins") and not details.trains("head_v2")
    config["point_readout"] = (
        "head_v2"  # a serving choice the package was not trained with
    )
    (copy / "decision_config.json").write_text(json.dumps(config))
    with pytest.raises(PackageError, match="not among the trained"):
        pkg.verify(copy)

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    codes = model.codes
    if len(codes) < BIN_COUNT:
        pytest.skip("the fixture package has fewer than 250 codes")
    schema = Schema(details.schema, codes, bins=True)
    question = schema.question("point_x")
    assert question.type == "bins" and len(question.options) == BIN_COUNT
    assert question.instructions == BIN_TEXT["point_x"].format(
        n=BIN_COUNT, first=codes[0], last=codes[BIN_COUNT - 1]
    )
    logits = torch.full((255,), -9.0)
    logits[132] = 9.0
    answer = bins_answer(logits, BIN_COUNT)
    assert answer["bin"] == 132 and answer["grid"] == 530.0 and answer["p"] > 0.99
    saved = model.schema
    model.schema = schema
    try:
        body = sky1(
            {
                **_step(png_url(400, 300, 1)),
                "questions": [{"name": "point_x"}, {"name": "point_y"}],
            }
        )
        item = model.plan_surface(
            "decisions", SurfaceRequest("decisions", body, None, False, 0.0)
        ).items[0]
        text = model.tokenizer.decode(item.ids, skip_special_tokens=False)
        assert (
            "point_x: Where is the target from left to right?" in text
            and f"\n{codes[0]}: 0" not in text
        )
        assert text.endswith("point_x:\npoint_y:")
    finally:
        model.schema = saved


def test_the_text_readout_parses_the_point_the_lm_head_writes():
    # MODEL #351: the text readout writes " {x}, {y}\n" on the 0-1000 grid after the marker
    from vllm_srun.families.sky1.readout import TextPoint, text_point, text_point_answer

    assert text_point(" 530, 742\n") == (530.0, 742.0)
    assert text_point("530,742") == (530.0, 742.0)
    assert text_point(" 1001, 5") is None and text_point(" left") is None
    # its confidence is the joint probability of the tokens written (the card's second look below 0.03)
    assert text_point_answer(TextPoint(500.0, 250.0, 0.0125), (2000, 1000)) == {
        "x": 1000.0,
        "y": 250.0,
        "grid_x": 500.0,
        "grid_y": 250.0,
        "confidence": 0.0125,
        "p_joint": 0.0125,
        "readout": "text",
    }


def test_a_package_trained_for_the_text_readout_names_its_lm_head(
    sky1_package, tmp_path
):
    # MODEL #351: decision_config's "trained" spells out "point_readouts" and "point_text"; the earlier "readouts"
    # key still reads
    import shutil

    from vllm_srun.errors import PackageError
    from vllm_srun.families.sky1 import package as pkg

    copy = tmp_path / "text"
    shutil.copytree(sky1_package, copy)
    path = copy / "decision_config.json"
    config = json.loads(path.read_text())
    config["point_readout"] = "text"
    config["trained"] = {
        "layouts": ["image_first"],
        "point_readouts": ["head", "head_v2"],
    }
    path.write_text(json.dumps(config))
    with pytest.raises(PackageError, match="point_readout"):
        pkg.verify(copy)  # not trained for it
    config["trained"] = {
        "layouts": ["image_first"],
        "point_readouts": ["head", "text"],
        "point_text": {"marker": "\nxy:", "max_new_tokens": 12},
    }
    path.write_text(json.dumps(config))
    details = pkg.verify(copy)
    assert (
        details.point_readout == "text"
        and details.trains("text")
        and not details.trains("bins")
    )
    assert details.point_text == {"marker": "\nxy:", "max_new_tokens": 12}
    assert details.lm_head_file.exists()
    config["trained"] = {"readouts": ["head", "text"]}
    path.write_text(json.dumps(config))
    assert pkg.verify(copy).trains("text")


def test_the_serving_choices_are_read_from_the_cards_serve_block(sky1_package, tmp_path):
    # dec-b-final and dec-c-final put "layout" and "point_readout" under "serve"; read only at the top level, the
    # runtime served the head and the card's text point never answered
    import shutil

    from vllm_srun.families.sky1 import package as pkg

    copy = tmp_path / "serve"
    shutil.copytree(sky1_package, copy)
    path = copy / "decision_config.json"
    config = json.loads(path.read_text())
    config.pop("point_readout", None)
    config["serve"] = {"layout": "image_first", "point_readout": "text"}
    config["trained"] = {
        "layouts": ["image_first"],
        "point_readouts": ["head", "text"],
        "point_text": {"marker": "\nxy:", "max_new_tokens": 12},
    }
    path.write_text(json.dumps(config))
    details = pkg.verify(copy)
    assert details.point_readout == "text" and details.point_text["max_new_tokens"] == 12
    config["point_readout"] = "head"  # the top level wins
    path.write_text(json.dumps(config))
    assert pkg.verify(copy).point_readout == "head"


def test_a_text_readout_point_is_written_after_the_marker_by_the_lm_head(
    sky1_client, png_url
):
    # the prompt is the decision prompt (its answer markers last) and the marker; the LM head writes the point
    from vllm_srun.api.schemas import sky1
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    engine = model.engine_model
    written = model.tokenizer.encode(" 530, 742", add_special_tokens=False).ids
    calls = []

    def generate_images(batch, *, max_new_tokens, eos_token_id, pad_token_id, probs=None):
        calls.append((batch.input_ids[0].tolist(), max_new_tokens, eos_token_id))
        if probs is not None:
            probs[0].extend([0.5] * len(written))
        return [written]

    saved = (model.point_text, model.xy_ids, model.head, model.head2)
    model.point_text = {"marker": "\nxy:", "max_new_tokens": 12}
    model.xy_ids = model.tokenizer.encode("\nxy:", add_special_tokens=False).ids
    model.head = model.head2 = None  # a package that answers points only as text
    engine.generate_images = generate_images
    try:
        body = sky1(_step(png_url(400, 300, 1)))
        plan = model.plan_surface(
            "decisions", SurfaceRequest("decisions", body, None, False, 0.0)
        )
        answers = model.finish_surface(plan, model.run(plan.items))["answers"]
        assert (answers["point"]["grid_x"], answers["point"]["grid_y"]) == (
            530.0,
            742.0,
        )
        assert answers["point"]["readout"] == "text"
        assert answers["point"]["p_joint"] == round(0.5 ** len(written), 6)
        ids, budget, eos = calls[0]
        assert (
            ids == [*plan.items[0].ids, *model.xy_ids]
            and budget == 12
            and eos == model.newline
        )
    finally:
        model.point_text, model.xy_ids, model.head, model.head2 = saved
        del engine.generate_images


def test_the_step_request_takes_the_heads_point_and_the_point_request_the_written_one(
    sky1_package, sky1_client, png_url
):
    # MODEL 10:27, the card's two requests: (1) the step request without bins answers the point with the head (the
    # fallback); (2) the point request, with point_x / point_y asked before it as trained, with the point the LM head
    # writes after "\nxy:" and its joint probability
    from vllm_srun.api.schemas import sky1
    from vllm_srun.families.sky1 import package as pkg
    from vllm_srun.families.sky1.schema import BIN_COUNT, Schema
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    if len(model.codes) < BIN_COUNT or model.head is None:
        pytest.skip("the fixture package has fewer than 250 codes or no head")
    engine = model.engine_model
    written = model.tokenizer.encode(" 530, 742", add_special_tokens=False).ids

    def generate_images(batch, *, max_new_tokens, eos_token_id, pad_token_id, probs=None):
        if probs is not None:
            probs[0].extend([0.1] * len(written))
        return [written]

    saved = (model.point_text, model.xy_ids, model.schema)
    model.point_text = {"marker": "\nxy:", "max_new_tokens": 12}
    model.xy_ids = model.tokenizer.encode("\nxy:", add_special_tokens=False).ids
    model.schema = Schema(pkg.verify(sky1_package).schema, model.codes, bins=True)
    engine.generate_images = generate_images

    def ask(questions):
        body = sky1({**_step(png_url(400, 300, 1)), "questions": questions})
        plan = model.plan_surface("decisions", SurfaceRequest("decisions", body, None, False, 0.0))
        return model.finish_surface(plan, model.run(plan.items))["answers"]

    try:
        step = ask([{"name": "state"}, {"name": "action"}, {"name": "point"}])
        assert step["point"].get("readout") != "text"
        point = ask([{"name": "state"}, {"name": "action"}, {"name": "point_x"}, {"name": "point_y"}, {"name": "point"}])
        assert point["point"]["readout"] == "text" and point["point"]["grid_x"] == 530.0
        assert point["point"]["p_joint"] == round(0.1 ** len(written), 6) < 0.03
    finally:
        model.point_text, model.xy_ids, model.schema = saved
        del engine.generate_images


def test_greedy_after_embeddings_matches_greedy_after_token_ids(sky1_client):
    # the text readout's decode (an image prompt as embeddings) against the text generate path, on a text prompt
    import torch

    from vllm_srun.engines.native.models.qwen3_5_decode import (
        greedy,
        greedy_embeds,
        rotary_positions,
    )

    runtime, _ = sky1_client
    backbone = runtime.lookup(None).model.engine_model.backbone
    table = backbone.embed_tokens.weight
    torch.manual_seed(0)
    weight = torch.randn(
        table.shape[0], table.shape[1], dtype=table.dtype, device=table.device
    )
    ids = torch.tensor([[11, 12, 13, 14, 15]], device=table.device)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        by_ids = greedy(backbone, weight, ids, mask, 6, None, 0)
        by_embeds = greedy_embeds(
            backbone,
            weight,
            backbone.embed_tokens(ids),
            rotary_positions(mask),
            6,
            None,
            0,
        )
    assert by_ids == by_embeds and len(by_ids[0]) == 6


def test_greedy_after_embeddings_can_read_its_prefills_hidden_states(sky1_client):
    # one prefill for the readouts and the decode: the hidden states it gathers are the readout pass's
    import torch

    from vllm_srun.engines.native.models.qwen3_5_decode import (
        greedy_embeds,
        rotary_positions,
    )

    runtime, _ = sky1_client
    backbone = runtime.lookup(None).model.engine_model.backbone
    table = backbone.embed_tokens.weight
    torch.manual_seed(0)
    weight = torch.randn(table.shape[0], table.shape[1], dtype=table.dtype, device=table.device)
    ids = torch.tensor([[11, 12, 13, 14, 15]], device=table.device)
    mask = torch.ones_like(ids)
    gathered: list[torch.Tensor] = []
    with torch.inference_mode():
        embeds, positions = backbone.embed_tokens(ids), rotary_positions(mask)
        alone = greedy_embeds(backbone, weight, embeds, positions, 6, None, 0)
        with_readouts = greedy_embeds(
            backbone, weight, embeds, positions, 6, None, 0, gather=torch.tensor([[1, 3]]), gathered=gathered
        )
        readout = backbone.forward_embeds(embeds, positions, None, None)[:, [1, 3]]
        none = greedy_embeds(
            backbone, weight, embeds, positions, 0, None, 0, gather=torch.tensor([[4]]), gathered=gathered
        )
        with pytest.raises(ValueError, match="gathered"):
            greedy_embeds(backbone, weight, embeds, positions, 1, None, 0, gather=torch.tensor([[1]]))
    assert with_readouts == alone and none == [[]]
    torch.testing.assert_close(gathered[0], readout, rtol=1e-4, atol=1e-4)
    assert gathered[1].shape == (1, 1, table.shape[1])


def test_one_pass_is_asked_per_request_or_by_the_operator(sky1_client, png_url, monkeypatch):
    from vllm_srun.api.schemas import sky1
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model

    def item(**options):
        body = sky1(_step(png_url(64, 64, 3), **({"options": options} if options else {})))
        return model.plan_surface("decisions", SurfaceRequest("decisions", body, None, False, 0.0)).items[0]

    monkeypatch.delenv("VLLM_SRUN_SKY1_ONE_PASS", raising=False)
    two, one = item(), item(one_pass=True)
    assert not two.one_pass and one.one_pass and one.cache_key != two.cache_key
    monkeypatch.setenv("VLLM_SRUN_SKY1_ONE_PASS", "1")
    assert item().one_pass and item().cache_key == one.cache_key
    assert not item(one_pass=False).one_pass and item(one_pass=False).cache_key == two.cache_key


def _same_answers(one, two, tolerance):
    if isinstance(one, float) and isinstance(two, float):
        return abs(one - two) <= tolerance
    if isinstance(one, dict) and isinstance(two, dict):
        return one.keys() == two.keys() and all(_same_answers(one[k], two[k], tolerance) for k in one)
    if isinstance(one, list) and isinstance(two, list):
        return len(one) == len(two) and all(_same_answers(a, b, tolerance) for a, b in zip(one, two))
    return bool(one == two)


def test_one_pass_reads_every_answer_from_the_written_points_prefill(sky1_client, png_url):
    # options.one_pass: the prompt plus "\nxy:" is prefilled once, the readouts are read at its answer markers and
    # image tokens and the point is decoded from its cache; the answers are the readout pass's plus the second
    # prefill's, and only one prefill runs
    import torch

    from vllm_srun.api.schemas import sky1
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    engine = model.engine_model
    table = engine.backbone.embed_tokens.weight
    generate, forward = engine.generate_images, engine.forward
    seen: list[tuple] = []

    def generate_images(batch, **kwargs):
        tokens = generate(batch, **kwargs)
        seen.append(("generate", tokens, [list(p) for p in kwargs["probs"]]))
        return tokens

    def counted_forward(batch):
        seen.append(("forward",))
        return forward(batch)

    def answers(one_pass):
        body = sky1(_step(png_url(400, 300, 1), options={"one_pass": one_pass}))
        plan = model.plan_surface("decisions", SurfaceRequest("decisions", body, None, False, 0.0))
        return model.finish_surface(plan, model.run(plan.items))["answers"]

    saved = (model.point_text, model.xy_ids, model.head, model.head2, engine.lm_head)
    torch.manual_seed(0)
    model.point_text = {"marker": "\nxy:", "max_new_tokens": 12}
    model.xy_ids = model.tokenizer.encode("\nxy:", add_special_tokens=False).ids
    model.head = model.head2 = None  # a package that answers points only as text
    engine.lm_head = torch.randn(table.shape[0], table.shape[1], dtype=table.dtype, device=table.device)
    engine.generate_images, engine.forward = generate_images, counted_forward
    try:
        two = answers(False)
        two_calls, seen[:] = list(seen), []
        one = answers(True)
        one_calls = list(seen)
    finally:
        model.point_text, model.xy_ids, model.head, model.head2, engine.lm_head = saved
        del engine.generate_images, engine.forward
    assert [c[0] for c in two_calls] == ["forward", "generate"] and [c[0] for c in one_calls] == ["generate"]
    assert one_calls[0][1:] == two_calls[1][1:] and len(one_calls[0][1][0]) > 0  # the same tokens and probabilities
    assert set(one) == {"state", "action", "target", "point"}
    assert _same_answers(one, two, 1e-4), (one, two)


def _text_prompt(backbone, length=5):
    import torch

    from vllm_srun.engines.native.models.qwen3_5_decode import rotary_positions

    table = backbone.embed_tokens.weight
    ids = torch.arange(11, 11 + length, device=table.device)[None]
    mask = torch.ones_like(ids)
    return ids, mask, rotary_positions(mask)


def _lm_head(backbone, seed=0):
    import torch

    table = backbone.embed_tokens.weight
    torch.manual_seed(seed)
    return torch.randn(table.shape[0], table.shape[1], dtype=table.dtype, device=table.device)


def test_extending_a_prefill_follows_its_steps(sky1_client):
    # several tokens in one forward after a cached prompt: what one-token steps compute, and the cache is left as it was
    import torch

    from vllm_srun.engines.native.models.qwen3_5_decode import extend, prefill, step

    runtime, _ = sky1_client
    backbone = runtime.lookup(None).model.engine_model.backbone
    ids, mask, _ = _text_prompt(backbone)
    tokens = [21, 22, 23]
    with torch.inference_mode():
        _, past = prefill(backbone, ids, mask)
        before = [tuple(t.clone() for t in layer) for layer in past]
        together = extend(backbone, torch.tensor([tokens], device=ids.device), past, ids.shape[1], ids.shape[1])
        stepped, cache, keys = [], past, mask
        for offset, token in enumerate(tokens):
            keys = torch.cat([keys, torch.ones_like(keys[:, :1])], dim=1)
            position = torch.tensor([ids.shape[1] + offset], device=ids.device)
            hidden, cache = step(backbone, torch.tensor([token], device=ids.device), cache, position, keys)
            stepped.append(hidden[0, -1])
    torch.testing.assert_close(together[0], torch.stack(stepped), rtol=1e-3, atol=1e-3)
    assert all(torch.equal(a, b) for old, new in zip(before, past) for a, b in zip(old, new))


def test_a_draft_is_kept_only_where_greedy_decoding_agrees(sky1_client, monkeypatch):
    # options.speculate's decode: whatever the draft, the tokens greedy decoding writes; a right draft costs one
    # forward, each wrong token one more, and a near tie hands the decode to today's steps
    import torch

    from vllm_srun.engines.native.models import qwen3_5_decode as decode

    runtime, _ = sky1_client
    backbone = runtime.lookup(None).model.engine_model.backbone
    weight = _lm_head(backbone)
    ids, _, positions = _text_prompt(backbone)
    gather = torch.tensor([[1, 3]], device=ids.device)
    forwards = []
    real_extend = decode.extend

    def counted(*args, **kwargs):
        forwards.append(args[1].shape[1])
        return real_extend(*args, **kwargs)

    monkeypatch.setattr(decode, "extend", counted)

    def speculate(guess, *, limit=6, eos=None, margin=decode.SPEC_MARGIN):
        probs, gathered = [[]], []
        forwards.clear()
        with torch.inference_mode():
            tokens = decode.speculate_embeds(
                backbone, weight, backbone.embed_tokens(ids), positions, limit, eos, 0,
                gather=gather, gathered=gathered, draft=lambda _: guess, probs=probs, margin=margin,
            )
        assert gathered[0].shape == (1, 2, backbone.embed_tokens.weight.shape[1])
        return tokens[0], probs[0], len(forwards)

    with torch.inference_mode():
        want_probs = [[]]
        want = decode.greedy_embeds(backbone, weight, backbone.embed_tokens(ids), positions, 6, None, 0, probs=want_probs)[0]
    assert len(want) == 6
    right, right_probs, right_forwards = speculate(want)
    assert right == want and right_forwards == 1
    assert all(abs(a - b) < 1e-3 for a, b in zip(right_probs, want_probs[0]))
    vocab = weight.shape[0]
    wrong = [*want]
    wrong[1], wrong[3] = (wrong[1] + 1) % vocab, (wrong[3] + 1) % vocab
    got, _, wrong_forwards = speculate(wrong)
    assert got == want and wrong_forwards == 3
    assert speculate([])[0] == want
    assert speculate(want, margin=1e9)[:2] == (want, want_probs[0])  # every call a near tie: today's steps
    with torch.inference_mode():
        until = decode.greedy_embeds(backbone, weight, backbone.embed_tokens(ids), positions, 6, want[2], 0)[0]
    assert speculate(want, eos=want[2])[0] == until
    assert speculate(want, limit=3)[0] == want[:3]


def test_the_bins_draft_is_the_point_between_the_best_bins_centres():
    import torch

    from vllm_srun.families.sky1.readout import bin_value

    logits = torch.full((250,), -20.0)
    logits[132] = 5.0
    assert bin_value(logits, 250) == 530  # bin 132 of 4 on the 0-1000 grid: its centre
    logits[133] = 5.0
    assert bin_value(logits, 250) == 532  # halfway to its neighbour's centre
    assert bin_value(torch.tensor([9.0, -9.0, -9.0, -9.0]), 4) == 125


def test_speculation_writes_the_one_pass_point(sky1_client, png_url):
    # options.speculate: the decode checks the bins' guess, and the answers are the one-pass answers
    from vllm_srun.api.schemas import sky1
    from vllm_srun.plugins.base import SurfaceRequest

    runtime, _ = sky1_client
    model = runtime.lookup(None).model
    engine = model.engine_model
    generate = engine.generate_images
    drafts = []

    def generate_images(batch, **kwargs):
        drafts.append(kwargs.get("draft"))
        return generate(batch, **kwargs)

    def answers(**options):
        body = sky1(_step(png_url(400, 300, 1), options=options))
        plan = model.plan_surface("decisions", SurfaceRequest("decisions", body, None, False, 0.0))
        assert plan.items[0].one_pass  # speculation reads the one prefill's readouts
        return model.finish_surface(plan, model.run(plan.items))["answers"]

    saved = (model.point_text, model.xy_ids, model.head, model.head2, engine.lm_head)
    model.point_text = {"marker": "\nxy:", "max_new_tokens": 12}
    model.xy_ids = model.tokenizer.encode("\nxy:", add_special_tokens=False).ids
    model.head = model.head2 = None
    engine.lm_head = _lm_head(engine.backbone)
    guess = model.tokenizer.encode(" 530, 742\n", add_special_tokens=False).ids
    model._draft = lambda item: (lambda gathered: guess)
    engine.generate_images = generate_images
    try:
        one = answers(one_pass=True)
        spec = answers(speculate=True)
    finally:
        model.point_text, model.xy_ids, model.head, model.head2, engine.lm_head = saved
        del engine.generate_images, model._draft
    assert drafts[0] is None and callable(drafts[1])
    assert _same_answers(spec, one, 1e-4), (spec, one)
