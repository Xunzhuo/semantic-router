"""The Sky-1 model family plugin: computer-use decision packages (``sky1-decision-v0.x``) on ``/v1/systemone``.

A request is one screenshot, the agent's state and the questions of a step, named by the schema the package was
trained with (``api/schemas.py`` reads the schema's wire format into the decisions request). The family renders it
as training did (``render.py``): the system turn, the screenshot, the state and every question with its options
under answer codes, the generation prompt with thinking off and one answer marker per question. One causal prefill
pass reads all of them: the code readout at each marker for choice, noul and score questions, and the point head
over the screenshot's image tokens for point questions. Nothing is generated, except a point the package writes
with the LM head (the text readout): today a second prefill over the prompt and its marker, then a short greedy
decode; with ``options.one_pass`` (or ``VLLM_SRUN_SKY1_ONE_PASS=1``, the operator's default) that one prefill also
gives every readout, so a request runs one prefill.

The screenshot is resized as training resized it (PIL bicubic to the factor-32 size within the package's
``max_pixels``), so the processor's own resize leaves it as it is, and the Qwen3.5 vision tower reads it. Requests
run one per forward; a forward of several requests runs their rows padded under the causal mask
(``ForwardBatch.states``).
"""

from __future__ import annotations

import math

import dataclasses
import hashlib
import os
import time
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from ...errors import (
    DEADLINE_EXCEEDED,
    INVALID_MODEL_OUTPUT,
    MAX_LENGTH_EXCEEDED,
    MediaError,
    PackageError,
    QuestionError,
)
from ...plugins.base import (
    BackboneSpec,
    DtypePolicy,
    EngineModel,
    Expired,
    ForwardBatch,
    ImageInputs,
    LMHeadSpec,
    LoadedModel,
    ModelFamily,
    ModelInfo,
    ModelSpec,
    PackageRef,
    Results,
    SurfacePlan,
    SurfaceRequest,
    UnsupportedSurfaceError,
    VerifiedPackage,
)
from ...registry.artifacts import canonical_json
from ..decision3 import images as img
from ..decision3 import prompt
from . import package as pkg
from .readout import (
    PointHead,
    PointHeadV2,
    bin_value,
    bins_answer,
    code_answer,
    load_point_head,
    load_point_head_v2,
    point_answer,
    text_point,
    TextPoint,
    text_point_answer,
)
from .render import QUESTIONS_SPLIT, markers, user_text
from .schema import BINS, FORMAT_PREFIX, POINT, Question, Schema, state_text

__all__ = ["Sky1Family", "Sky1Model"]

VISION_TOWER = "vision"
COLON = ":"
ONE_PASS_ENV = "VLLM_SRUN_SKY1_ONE_PASS"
SPECULATE_ENV = "VLLM_SRUN_SKY1_SPECULATE"


@dataclass(frozen=True)
class Sky1Item:
    """One request: its token IDs (the screenshot's placeholder expanded), where its markers and image tokens are,
    and the questions in request order."""

    ids: list[int]
    image: img.ProcessedImage
    markers: tuple[int, ...]
    image_start: int
    questions: tuple[Question, ...]
    grid: tuple[int, int]
    size: tuple[int, int]
    cache_key: str | None = None
    one_pass: bool = False
    speculate: bool = False


@dataclass
class Sky1Plan:
    questions: tuple[Question, ...]
    received: float
    errors: dict[str, dict[str, Any]] = field(default_factory=dict)


class Sky1Family(ModelFamily):
    name = "sky1"
    surfaces = frozenset({"decisions"})
    fixture_writer = "vllm_srun.testing.sky1"

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        return {
            "surfaces": sorted(cls.surfaces),
            "formats": [f"{FORMAT_PREFIX}x"],
            "question_types": ["choice", "noul", "score", POINT],
            "modalities": ["text", "image"],
        }

    def detect(self, package: PackageRef) -> bool:
        return pkg.is_package(package.root)

    def verify(self, package: PackageRef) -> VerifiedPackage:
        details = pkg.verify(package.root)
        manifest = {
            "files_sha256": details.files_sha256,
            "parameters": details.parameters,
        }
        return VerifiedPackage(
            ref=package,
            family=self.name,
            model_name=str(details.decision_config.get("name") or package.root.name),
            manifest=manifest,
            manifest_sha256=hashlib.sha256(
                canonical_json(manifest).encode()
            ).hexdigest(),
            model_sha256=details.model_sha256,
            max_input_tokens=details.max_input_tokens,
            licence=details.decision_config.get("licence"),
            loaded_parameters=sum(details.parameters.values()),
            details={"package": details},
        )

    def describe(self, package: VerifiedPackage) -> ModelSpec:
        details: pkg.Sky1Package = package.details["package"]
        weights = tuple(
            details.root / name
            for name in details.weights
            if name.endswith(".safetensors")
        )
        backbone = BackboneSpec(
            model_type="qwen3_5_text",
            # training read every request causally (one block, plain causal attention)
            config={**details.config["text_config"], "attention_mode": "causal"},
            weight_files=weights,
            weight_prefix=details.text_prefix,
            # the text readout writes its point with the LM head (#351); the other readouts never read it
            lm_head=LMHeadSpec(
                tied=False, weight_file=details.lm_head_file, tensor="lm_head.weight"
            )
            if details.point_readout == "text"
            else None,
        )
        return ModelSpec(
            name=package.model_name,
            backbone=backbone,
            dtype=DtypePolicy(
                autocast=None, bf16_resident=False, gpu_weights="bfloat16"
            ),
            max_input_tokens=package.max_input_tokens,
            requires=backbone.requires,
            towers={
                VISION_TOWER: BackboneSpec(
                    model_type="qwen3_5_vision",
                    config=details.config["vision_config"],
                    weight_files=weights,
                    weight_prefix=details.vision_prefix,
                )
            },
        )

    def load(
        self, package: VerifiedPackage, spec: ModelSpec, engine_model: EngineModel
    ) -> Sky1Model:
        from safetensors.torch import load_file

        details: pkg.Sky1Package = package.details["package"]
        decision = details.decision_config
        root = details.root
        pkg.check_chat_template(root)
        backend, pad_id = pkg.load_tokenizer(root)
        prompt.check_codes(backend, decision["codes"], decision["token_ids"])
        device = engine_model.device
        readout = load_file(str(root / pkg.READOUT))["weight"].to(
            device, torch.bfloat16
        )
        hidden = int(details.config["text_config"]["hidden_size"])
        head = load_point_head(
            load_file(str(root / pkg.POINT_HEAD)), hidden, details.point_dim
        )
        head = head.to(device, torch.bfloat16)
        head2 = (
            load_point_head_v2(
                load_file(str(root / pkg.POINT_HEAD_V2)), hidden, details.head_v2_config
            ).to(device)
            if details.point_readout == "head_v2"
            else None
        )
        image_token = backend.token_to_id(prompt.IMAGE_TOKEN)
        if image_token != details.config.get("image_token_id"):
            raise PackageError("the tokenizer's image token differs from config.json")
        # the shared processor caps at its own 1,638,400 pixels; Sky-1's budget is the package's (or the operator's)
        settings = dataclasses.replace(
            img.ProcessorSettings.from_config(details.image_processor),
            max_pixels=details.max_pixels,
        )
        parameters = (
            engine_model.parameter_count()
            + readout.numel()
            + sum(p.numel() for p in head.parameters())
        )
        info = ModelInfo(
            id=package.model_name,
            family=self.name,
            repo=package.ref.repo_id,
            revision=package.ref.revision,
            model_sha256=package.model_sha256,
            manifest_sha256=package.manifest_sha256,
            surfaces=tuple(sorted(self.surfaces)),
            question_types=("choice", "noul", "score", POINT),
            limits={
                "max_input_tokens": package.max_input_tokens,
                "image_max_pixels": details.max_pixels,
                "max_options": 255,
            },
            licence=package.licence,
            parameters=parameters,
            dtype="bf16",
            modalities=("text", "image"),
        )
        return Sky1Model(
            info,
            engine_model,
            details,
            backend,
            pad_id,
            readout,
            head,
            settings,
            image_token,
            head2=head2,
        )


class Sky1Model(LoadedModel[Sky1Item, "dict[str, Any] | None"]):
    """A Sky-1 package bound to its engine model."""

    def __init__(
        self,
        info: ModelInfo,
        engine_model: EngineModel,
        details: pkg.Sky1Package,
        tokenizer: Any,
        pad_id: int,
        readout: torch.Tensor,
        head: PointHead,
        settings: img.ProcessorSettings,
        image_token: int,
        head2: PointHeadV2 | None = None,
    ):
        self.info = info
        self.engine_model = engine_model
        self.codes: list[str] = list(details.decision_config["codes"])
        self.schema = Schema(details.schema, self.codes, bins=details.trains("bins"))
        self.tokenizer = tokenizer
        self.prompts = prompt.PromptEncoder(tokenizer)
        self.pad_id = pad_id
        self.readout = readout
        self.head = head
        self.head2 = head2  # stage B's second point head, when the package's point_readout names it (FP32)
        # the text readout (#351): the point as the LM head writes it after the marker, " x, y" on the 0-1000 grid
        self.point_text = (
            details.point_text if details.point_readout == "text" else None
        )
        self.xy_ids: list[int] = (
            tokenizer.encode(self.point_text["marker"], add_special_tokens=False).ids
            if self.point_text
            else []
        )
        newline = tokenizer.encode("\n", add_special_tokens=False).ids
        self.newline = newline[0] if len(newline) == 1 else None
        self.settings = settings
        self.image_token = image_token
        self.max_pixels = details.max_pixels
        self.text_first = details.text_first
        self.limit = info.limits["max_input_tokens"]
        colon = tokenizer.encode(COLON, add_special_tokens=False).ids
        if len(colon) != 1:
            raise PackageError("the tokenizer does not read a colon as one token")
        self.colon = colon[0]

    # ------------------------------------------------------------------ planning

    def plan_surface(
        self, surface: str, request: SurfaceRequest
    ) -> SurfacePlan[Sky1Item]:
        if surface != "decisions":
            raise UnsupportedSurfaceError(surface, self.info.id)
        body = request.body
        if body.get("schema") != self.schema.id:
            raise ValueError(
                f"schema {body.get('schema')!r}: model {self.info.id} reads {self.schema.id!r} requests"
            )
        state = body.get("state")
        if not isinstance(state, dict):
            raise ValueError("state must be an object (the schema's state.text_fields)")
        images = body.get("images")
        if not isinstance(images, list) or len(images) != 1:
            raise ValueError(
                "a Sky-1 request carries exactly one screenshot (media.screenshot)"
            )
        questions = self._questions(body.get("questions"))
        image, size = self._screenshot(images[0])
        text = user_text(state_text(state), questions, self.codes)
        if self.text_first:  # training's messages(text_first=True): the state, the screenshot, then the questions
            head, tail = text.split(QUESTIONS_SPLIT, 1)
            user: list[Any] = [head, *prompt.IMAGE_PLACEHOLDER, "Questions:\n" + tail]
        else:
            user = [*prompt.IMAGE_PLACEHOLDER, text]
        parts: prompt.Prompt = [
            prompt.IM_START,
            f"system\n{self.schema.system}",
            prompt.IM_END,
            "\n",
            prompt.IM_START,
            "user\n",
            *user,
            *prompt.GENERATION,
            markers(questions),
        ]
        ids = self._expand(self.prompts.encode(parts).ids, image)
        if len(ids) > self.limit:
            raise QuestionError(
                MAX_LENGTH_EXCEEDED,
                f"the request takes {len(ids):,} input tokens, over the model's {self.limit:,}",
            )
        anchors = self._anchors(ids, questions)
        start = ids.index(self.image_token)
        merge = self.settings.merge_size
        grid = (image.grid[1] // merge, image.grid[2] // merge)
        speculate = flag_of(body, "speculate", SPECULATE_ENV)
        one_pass = speculate or flag_of(body, "one_pass", ONE_PASS_ENV)  # the draft reads that one prefill's readouts
        # a one-pass answer may differ from the two passes' in the readouts' last bits: its own cache entries
        keyed: list[Any] = [ids, image.digest]
        keyed += ["one-pass"] if one_pass else []
        keyed += ["speculate"] if speculate else []
        key = hashlib.sha256(canonical_json(keyed).encode()).hexdigest()
        item = Sky1Item(ids, image, anchors, start, questions, grid, size, key, one_pass, speculate)
        return SurfacePlan(
            surface, [item], len(ids), state=Sky1Plan(questions, request.received)
        )

    def _questions(self, raw: Any) -> tuple[Question, ...]:
        if not isinstance(raw, list) or not raw:
            raise ValueError("questions must be a non-empty list of {name, options?}")
        out: list[Question] = []
        for index, entry in enumerate(raw):
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise ValueError(f"questions[{index}] needs a name")
            extra = sorted(set(entry) - {"name", "options"})
            if extra:
                raise ValueError(f"questions[{index}] has unknown fields {extra}")
            options = entry.get("options")
            if options is not None and (
                not isinstance(options, list)
                or not all(isinstance(o, str) for o in options)
            ):
                raise ValueError(
                    f"questions[{index}].options must be a list of strings"
                )
            if any(q.name == entry["name"] for q in out):
                raise ValueError(f"question {entry['name']!r} is asked twice")
            out.append(self.schema.question(entry["name"], options))
        return tuple(out)

    def _screenshot(self, value: Any) -> tuple[img.ProcessedImage, tuple[int, int]]:
        """The screenshot as training read it, and its size as sent (points are answered in its pixels)."""
        from PIL import Image

        try:
            picture, digest = img.decode(value)
        except MediaError as exc:
            raise exc.at("media.screenshot") from exc
        size = picture.size
        height, width = img.smart_resize(
            picture.height,
            picture.width,
            self.settings.factor,
            self.settings.min_pixels,
            self.max_pixels,
        )
        if (width, height) != size:
            picture = picture.resize((width, height), Image.Resampling.BICUBIC)
        return img.preprocess(picture, digest, self.settings), size

    def _expand(self, ids: list[int], image: img.ProcessedImage) -> list[int]:
        if ids.count(self.image_token) != 1:
            raise ValueError("the request's text holds an image placeholder")
        at = ids.index(self.image_token)
        return [*ids[:at], *[self.image_token] * image.tokens, *ids[at + 1 :]]

    def _anchors(
        self, ids: list[int], questions: tuple[Question, ...]
    ) -> tuple[int, ...]:
        """Each question's marker colon, as training finds it (decision/render.py): the colons of the markers' tail."""
        tail = len(
            self.tokenizer.encode(markers(questions), add_special_tokens=False).ids
        )
        start = len(ids) - tail
        found = tuple(
            start + j for j, token in enumerate(ids[start:]) if token == self.colon
        )
        if len(found) != len(questions):
            raise ValueError(
                "the answer markers did not tokenize one colon per question"
            )
        return found

    # ------------------------------------------------------------------ forwards

    def run(self, items: list[Sky1Item]) -> list[dict[str, Any] | None]:
        return [self._forward(item) for item in items]

    def _forward(self, item: Sky1Item) -> dict[str, Any] | None:
        engine = self.engine_model
        device = engine.device
        count = item.image.tokens
        features = engine.tower_features(
            VISION_TOWER, item.image.pixel_values.to(device), [item.image.grid]
        )
        length = len(item.ids)
        positions = [*item.markers, *range(item.image_start, item.image_start + count)]
        writes = self._writes_point(item)
        written: TextPoint | None = None
        if writes and item.one_pass:
            gathered: list[torch.Tensor] = []
            draft = self._draft(item) if item.speculate else None
            written = self._point_text(item, features, gather=positions, gathered=gathered, draft=draft)
            hidden = gathered[0][0]
        else:
            output = engine.forward(
                ForwardBatch(
                    input_ids=torch.tensor([item.ids]),
                    attention_mask=torch.ones((1, length), dtype=torch.long),
                    gather=torch.tensor([positions]),
                    query=torch.tensor([item.markers[-1]]),
                    lengths=[length],
                    images=ImageInputs(
                        pixel_values=None,
                        grids=[item.image.grid],
                        token_id=self.image_token,
                        tower=VISION_TOWER,
                        features=features,
                    ),
                )
            )
            hidden = output.gathered[0]
            if writes:
                written = self._point_text(item, features)
        marks, image = hidden[: len(item.markers)], hidden[len(item.markers) :]
        values: dict[str, Any] = {}
        with torch.inference_mode():
            logits = F.linear(marks.to(self.readout.dtype), self.readout).float()
            for index, question in enumerate(item.questions):
                if question.type == POINT and writes:
                    values[question.name] = written
                elif question.type == POINT:
                    if self.head2 is not None:
                        probs, best, offset = self.head2.locate(
                            marks[index].float(), image.float(), item.grid
                        )
                    else:
                        probs, best, offset = self.head.locate(
                            marks[index].to(torch.bfloat16), image.to(torch.bfloat16)
                        )
                    values[question.name] = (probs.cpu(), best, offset.cpu())
                else:
                    values[question.name] = logits[index].cpu()
        return values

    def _draft(self, item: Sky1Item) -> Callable[[torch.Tensor], list[int]] | None:
        """The point as the bins read it, " x, y" and the line's end, for the decode to check rather than write token
        by token (options.speculate); only where point_x and point_y are asked, as the card's point request asks."""
        names = [q.name for q in item.questions]
        if "point_x" not in names or "point_y" not in names:
            return None
        ix, iy = names.index("point_x"), names.index("point_y")
        nx, ny = len(item.questions[ix].options), len(item.questions[iy].options)

        def draft(gathered: torch.Tensor) -> list[int]:
            marks = gathered[0][[ix, iy]]
            logits = F.linear(marks.to(self.readout.dtype), self.readout).float()
            x, y = bin_value(logits[0], nx), bin_value(logits[1], ny)
            ids: list[int] = self.tokenizer.encode(f" {x}, {y}\n", add_special_tokens=False).ids
            return ids

        return draft

    def _writes_point(self, item: Sky1Item) -> bool:
        """The card's two requests (MODEL 10:27): the step request (no bins) takes the head's point, the point
        request (the bins asked before it, as trained) the point the LM head writes."""
        if self.point_text is None or not any(q.type == POINT for q in item.questions):
            return False
        asks_bins = any(q.type == BINS for q in item.questions)
        return asks_bins or (self.head is None and self.head2 is None)

    def _point_text(
        self,
        item: Sky1Item,
        features: torch.Tensor,
        *,
        gather: list[int] | None = None,
        gathered: list[torch.Tensor] | None = None,
        draft: Callable[[torch.Tensor], list[int]] | None = None,
    ) -> TextPoint | None:
        """The point as the LM head writes it after the answer markers and the text readout's marker (#351):
        " x, y" on the 0-1000 grid within max_new_tokens, with the joint probability of its tokens; None when what
        it writes is not a point. With ``gather`` (positions before the marker), the same prefill's hidden states
        there are appended to ``gathered``: under causal attention they are the readout pass's, so the request
        needs no other prefill."""
        assert self.point_text is not None
        ids = [*item.ids, *self.xy_ids]
        probs: list[list[float]] = [[]]
        extra: dict[str, Any] = {} if gather is None else {"gathered": gathered}
        if draft is not None:
            extra["draft"] = draft
        tokens = self.engine_model.generate_images(
            ForwardBatch(
                input_ids=torch.tensor([ids]),
                attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                gather=torch.tensor([gather if gather is not None else [len(ids) - 1]]),
                query=torch.tensor([len(ids) - 1]),
                lengths=[len(ids)],
                images=ImageInputs(
                    pixel_values=None,
                    grids=[item.image.grid],
                    token_id=self.image_token,
                    tower=VISION_TOWER,
                    features=features,
                ),
            ),
            max_new_tokens=int(self.point_text["max_new_tokens"]),
            eos_token_id=self.newline,
            pad_token_id=self.pad_id,
            probs=probs,
            **extra,
        )
        point = text_point(self.tokenizer.decode(tokens[0]))
        if point is None:
            return None
        return TextPoint(*point, math.prod(probs[0]) if probs[0] else 0.0)

    # ------------------------------------------------------------------ answers

    def finish_surface(
        self, plan: SurfacePlan[Sky1Item], results: Results[dict[str, Any] | None]
    ) -> dict[str, Any]:
        state: Sky1Plan = plan.state
        item = plan.items[0]
        if isinstance(results, Expired) or isinstance(results[0], Expired):
            answers = {
                q.name: {"type": q.type, "error": DEADLINE_EXCEEDED}
                for q in state.questions
            }
        else:
            answers = self._answers(item, results[0])
        return {
            "answers": answers,
            "ms": round((time.monotonic() - state.received) * 1000, 1),
        }

    def _answers(self, item: Sky1Item, values: dict[str, Any] | None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for question in item.questions:
            value = None if values is None else values.get(question.name)
            if value is None:
                out[question.name] = {
                    "type": question.type,
                    "error": INVALID_MODEL_OUTPUT,
                }
            elif question.type == POINT and isinstance(value, TextPoint):
                out[question.name] = text_point_answer(value, item.size)
            elif question.type == POINT:
                probs, best, offset = value
                out[question.name] = point_answer(
                    probs, best, offset, item.grid, item.size
                )
            elif question.type == BINS:
                out[question.name] = bins_answer(value, len(question.options))
            else:
                out[question.name] = code_answer(value, question, self.codes)
        return out


def flag_of(body: dict[str, Any], option: str, env: str) -> bool:
    """A request option (the runtime checked it is a boolean), else the operator's default in ``env``."""
    options = body.get("options")
    asked = options.get(option) if isinstance(options, dict) else None
    if isinstance(asked, bool):
        return asked
    return os.environ.get(env, "").strip() == "1"
