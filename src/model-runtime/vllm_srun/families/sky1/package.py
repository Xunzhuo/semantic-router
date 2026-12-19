"""Sky-1 packages as its training code writes them.

A package is a Hugging Face checkpoint of a Qwen3.5 model with its vision tower, in the base's tensor names, plus:

- ``readout.safetensors``: the output rows of the 255 answer codes (``weight``, 255 x hidden);
- ``point_head.safetensors``: the point head (``q``, ``k``, ``off1``, ``off2``);
- ``decision_config.json``: the schema id (``format``), the codes and their token IDs, the point head's width, the
  schema file's name and the training settings the runtime reproduces (``max_pixels``, ``image_token_id``);
- the schema file itself.

Training writes no manifest, so the family hashes every file it loads, and the model's identity is the digest of
those hashes and the inference fields of ``decision_config.json``. Nothing in a package is imported or executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...errors import PackageError
from ...registry.artifacts import (
    named_files,
    read_json,
    safetensors_header,
    sha256_file,
)
from ..decision3.prompt import KNOWN_CHAT_TEMPLATES
from .schema import FORMAT_PREFIX, MAX_OPTIONS

CONFIG = "decision_config.json"
READOUT = "readout.safetensors"
POINT_HEAD = "point_head.safetensors"
POINT_HEAD_V2 = "head_v2/point_head.safetensors"  # stage B's second point head, read when point_readout says so
POINT_HEAD_V2_CONFIG = "head_v2/config.json"
READOUTS = (
    "head",
    "head_v2",
    "text",
)  # what answers a point question (decision_config's point_readout): a point head, or the LM head writing "x, y"
# decision_config's "trained" ({"layouts": [...], "point_readouts": [...]}, MODEL #351; "readouts" before it): what
# the package can serve; the serving fields "layout" and "point_readout" pick one of them, and "bins" there adds
# point_x / point_y; "point_text" holds the text readout's marker and token budget
POINT_TEXT = {"marker": "\nxy:", "max_new_tokens": 12}
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    CONFIG,
    READOUT,
    POINT_HEAD,
)
# Transformers 5 saves the image processor's settings inside processor_config.json; older exports beside it.
PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json")
WEIGHT_INDEX = "model.safetensors.index.json"
INFERENCE_FIELDS = (
    "format",
    "codes",
    "token_ids",
    "point_head",
    "schema_file",
    "max_pixels",
    "image_token_id",
    "layout",
    "point_readout",
    "trained",
)
LAYOUTS = (
    "image_first",
    "text_first",
)  # where the state goes: after the screenshot, or before it
TEXT_PREFIXES = ("model.language_model.", "language_model.")
VISION_PREFIXES = ("model.visual.", "visual.")
# Tensors a decision model never reads: the language-model head (the readout holds its code rows) and
# multi-token prediction layers.
UNREAD_PREFIXES = ("lm_head.", "mtp.", "model.mtp.")
POINT_TENSORS = {
    "q.weight",
    "k.weight",
    "off1.weight",
    "off1.bias",
    "off2.weight",
    "off2.bias",
}
# Training's screenshot budget when decision_config.json does not name one (train/sft2.py --max-pixels).
DEFAULT_MAX_PIXELS = 1_024_000
MAX_PIXELS_ENV = "VLLM_SRUN_SKY1_MAX_PIXELS"
MIN_INPUT_TOKENS = 16
COLOUR_CHANNELS = 3
# Chat templates that render a system turn, a user turn (an image, then text) and the thinking-off generation
# prompt as decision3's prompt module does: Decision 3.0's Qwen3.5 templates, and Qwen3.5-9B's.
CHAT_TEMPLATES = KNOWN_CHAT_TEMPLATES


@dataclass(frozen=True)
class Sky1Package:
    """What the family needs after verification."""

    root: Path
    decision_config: dict[str, Any]
    config: dict[str, Any]
    schema: dict[str, Any]
    weights: tuple[str, ...]
    text_prefix: str
    vision_prefix: str
    image_processor: dict[str, Any]
    files_sha256: dict[str, str]
    model_sha256: str
    parameters: dict[str, int]
    max_input_tokens: int

    @property
    def max_pixels(self) -> int:
        """The screenshot budget: the operator's (``VLLM_SRUN_SKY1_MAX_PIXELS``, dynamic resolution: a large
        screen keeps more of its pixels, at more image tokens), else the one training used."""
        override = os.environ.get(MAX_PIXELS_ENV, "").strip()
        if override:
            return int(override)
        return int(self.decision_config.get("max_pixels") or DEFAULT_MAX_PIXELS)

    @property
    def point_dim(self) -> int:
        return int(self.decision_config["point_head"]["dim"])

    @property
    def point_readout(self) -> str:
        return str(self.decision_config.get("point_readout", READOUTS[0]))

    def trains(self, readout: str) -> bool:
        """Whether decision_config's "trained" lists this readout (unknown keys there are ignored)."""
        return readout in trained_readouts(self.decision_config.get("trained"))

    @property
    def point_text(self) -> dict[str, Any]:
        """The text readout's marker (after the last answer marker) and token budget (#351's "point_text")."""
        trained = self.decision_config.get("trained")
        spec = trained.get("point_text") if isinstance(trained, dict) else None
        spec = spec if isinstance(spec, dict) else {}
        return {
            "marker": str(spec.get("marker", POINT_TEXT["marker"])),
            "max_new_tokens": int(
                spec.get("max_new_tokens", POINT_TEXT["max_new_tokens"])
            ),
        }

    @property
    def lm_head_file(self) -> Path:
        """The weight file that holds lm_head.weight, which the text readout writes its point with."""
        index = self.root / WEIGHT_INDEX
        if index.exists():
            weight_map = read_json(index, mapping=True).get("weight_map")
            name = (
                weight_map.get("lm_head.weight")
                if isinstance(weight_map, dict)
                else None
            )
            if isinstance(name, str) and name:
                return self.root / name
        return self.root / "model.safetensors"

    @property
    def head_v2_config(self) -> dict[str, Any]:
        config: dict[str, Any] = read_json(
            self.root / POINT_HEAD_V2_CONFIG, mapping=True
        )
        return config

    @property
    def text_first(self) -> bool:
        """The state before the screenshot and the questions after it (stage B's "layout": "text_first"), so the
        screenshot's tokens attend to the instruction; image_first (the default) is stage A's order."""
        return str(self.decision_config.get("layout", LAYOUTS[0])) == "text_first"


def is_package(root: Path) -> bool:
    """A Sky-1 export: ``decision_config.json`` names a ``sky1-decision-v0.x`` schema."""
    path = Path(root) / CONFIG
    if not path.is_file():
        return False
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return isinstance(config, dict) and str(config.get("format", "")).startswith(
        FORMAT_PREFIX
    )


def check_decision_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict) or not str(config.get("format", "")).startswith(
        FORMAT_PREFIX
    ):
        raise PackageError(f"{CONFIG} must name a {FORMAT_PREFIX}x format")
    serve = config.get("serve")
    if isinstance(serve, dict):
        # stage B's and C's packages name their serving choices in the card's serve block ("serve": {"layout",
        # "point_readout"}); the top level, when it sets them, wins
        for field in ("layout", "point_readout"):
            if field not in config and isinstance(serve.get(field), str):
                config[field] = serve[field]
    codes, ids = config.get("codes"), config.get("token_ids")
    if (
        not isinstance(codes, list)
        or not isinstance(ids, list)
        or len(codes) != MAX_OPTIONS
        or len(ids) != MAX_OPTIONS
        or not all(isinstance(c, str) and c for c in codes)
        or not all(type(i) is int and i >= 0 for i in ids)
        or len(set(codes)) != MAX_OPTIONS
        or len(set(ids)) != MAX_OPTIONS
    ):
        raise PackageError(f"{CONFIG} needs {MAX_OPTIONS} distinct codes and token IDs")
    point = config.get("point_head")
    if (
        not isinstance(point, dict)
        or type(point.get("dim")) is not int
        or point["dim"] < 1
    ):
        raise PackageError(f"{CONFIG} needs point_head.dim")
    name = config.get("schema_file")
    if not isinstance(name, str) or "/" in name or not name.endswith(".json"):
        raise PackageError(f"{CONFIG} needs the schema file's name (schema_file)")
    pixels = config.get("max_pixels")
    if pixels is not None and (type(pixels) is not int or pixels < 32 * 32):
        raise PackageError(f"{CONFIG} max_pixels must be a pixel count")
    if config.get("layout", LAYOUTS[0]) not in LAYOUTS:
        raise PackageError(f"{CONFIG} layout must be one of {', '.join(LAYOUTS)}")
    if config.get("point_readout", READOUTS[0]) not in READOUTS:
        raise PackageError(
            f"{CONFIG} point_readout must be one of {', '.join(READOUTS)}"
        )
    trained = config.get("trained")
    if trained is not None:
        if not isinstance(trained, dict):
            raise PackageError(
                f"{CONFIG} trained must be an object (layouts, readouts)"
            )
        for field, key, default in (
            ("layout", "layouts", LAYOUTS[0]),
            ("point_readout", "point_readouts", READOUTS[0]),
        ):
            listed = (
                trained.get(key)
                if key != "point_readouts"
                else trained_readouts(trained) or None
            )
            if isinstance(listed, list) and config.get(field, default) not in listed:
                raise PackageError(
                    f"{CONFIG} {field} {config.get(field, default)!r} is not among the trained {key}"
                )
    return config


def trained_readouts(trained: Any) -> list[str]:
    """The point readouts a package was trained for: #351's "point_readouts", or the earlier "readouts"."""
    if not isinstance(trained, dict):
        return []
    listed = trained.get("point_readouts", trained.get("readouts"))
    return [str(r) for r in listed] if isinstance(listed, list) else []


def check_config(config: Any) -> dict[str, Any]:
    """``config.json``: a Qwen3.5 model with a text config and a vision config."""
    if not isinstance(config, dict) or config.get("model_type") != "qwen3_5":
        raise PackageError("config.json must describe a qwen3_5 model")
    if (
        not isinstance(config.get("text_config"), dict)
        or config["text_config"].get("model_type") != "qwen3_5_text"
    ):
        raise PackageError("config.json needs a qwen3_5_text text_config")
    if (
        not isinstance(config.get("vision_config"), dict)
        or config["vision_config"].get("model_type") != "qwen3_5_vision"
    ):
        raise PackageError("config.json needs a qwen3_5_vision vision_config")
    return config


def image_processor(root: Path) -> tuple[str, dict[str, Any]]:
    """(file, the Qwen2-VL image processor's settings) from processor_config.json or preprocessor_config.json."""
    for name in PROCESSOR_FILES:
        if not (root / name).is_file():
            continue
        config = read_json(root / name, mapping=True)
        nested = config.get("image_processor")
        settings = nested if isinstance(nested, dict) else config
        kind = settings.get("image_processor_type")
        if kind not in ("Qwen2VLImageProcessorFast", "Qwen2VLImageProcessor"):
            raise PackageError(f"unsupported image processor {kind!r} in {name}")
        for key in ("patch_size", "temporal_patch_size", "merge_size"):
            if type(settings.get(key)) is not int or settings[key] < 1:
                raise PackageError(f"{name} needs a positive {key}")
        for key in ("image_mean", "image_std"):
            values = settings.get(key)
            if (
                not isinstance(values, list)
                or len(values) != COLOUR_CHANNELS
                or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in values
                )
            ):
                raise PackageError(f"{name} needs three {key} values")
        if any(v == 0 for v in settings["image_std"]):
            raise PackageError("image_std must not contain zero")
        return name, settings
    raise PackageError(
        "the package has no image processor settings (processor_config.json)"
    )


def weight_files(root: Path) -> tuple[str, ...]:
    index = root / WEIGHT_INDEX
    if index.is_file():
        mapping = read_json(index, mapping=True).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise PackageError(f"{WEIGHT_INDEX} has no weight_map")
        return (WEIGHT_INDEX, *sorted(set(mapping.values())))
    if (root / "model.safetensors").is_file():
        return ("model.safetensors",)
    raise PackageError("the package has no model*.safetensors weights")


def tensor_groups(
    root: Path, weights: tuple[str, ...]
) -> tuple[dict[str, int], str, str]:
    """Parameter counts of the text backbone and the vision tower, and their name prefixes."""
    counts = {"text": 0, "vision": 0}
    prefixes: dict[str, set[str]] = {"text": set(), "vision": set()}
    for name in weights:
        if not name.endswith(".safetensors"):
            continue
        for tensor, meta in safetensors_header(root / name).items():
            if tensor == "__metadata__" or tensor.startswith(UNREAD_PREFIXES):
                continue
            shape = meta.get("shape") if isinstance(meta, dict) else None
            if not isinstance(shape, list) or any(
                type(d) is not int or d < 0 for d in shape
            ):
                raise PackageError(f"invalid tensor shape in {name}: {tensor}")
            vision = next((p for p in VISION_PREFIXES if tensor.startswith(p)), None)
            text = next((p for p in TEXT_PREFIXES if tensor.startswith(p)), None)
            if vision is None and text is None:
                raise PackageError(
                    f"checkpoint tensor {tensor!r} belongs to no known module"
                )
            group = "vision" if vision else "text"
            prefixes[group].add(vision or text or "")
            counts[group] += math.prod(shape)
    if len(prefixes["text"]) != 1 or len(prefixes["vision"]) != 1:
        raise PackageError("the checkpoint needs one text and one vision tensor prefix")
    return counts, next(iter(prefixes["text"])), next(iter(prefixes["vision"]))


def _matrix(root: Path, name: str) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for tensor, meta in safetensors_header(root / name).items():
        if tensor == "__metadata__":
            continue
        shape = meta.get("shape") if isinstance(meta, dict) else None
        if not isinstance(shape, list) or any(
            type(d) is not int or d < 1 for d in shape
        ):
            raise PackageError(f"invalid tensor shape in {name}: {tensor}")
        shapes[tensor] = shape
    return shapes


def check_heads(root: Path, hidden: int, dim: int) -> dict[str, int]:
    """The readout and point head shapes against the backbone's width; their parameter counts."""
    readout = _matrix(root, READOUT)
    if set(readout) != {"weight"} or readout["weight"] != [MAX_OPTIONS, hidden]:
        raise PackageError(
            f"{READOUT} must hold one weight of shape {[MAX_OPTIONS, hidden]}"
        )
    point = _matrix(root, POINT_HEAD)
    expected = {
        "q.weight": [dim, hidden],
        "k.weight": [dim, hidden],
        "off1.weight": [dim, hidden + dim],
        "off1.bias": [dim],
        "off2.weight": [2, dim],
        "off2.bias": [2],
    }
    if point != expected:
        raise PackageError(
            f"{POINT_HEAD} tensors differ from a point head of width {dim} over {hidden}"
        )
    return {
        "readout": MAX_OPTIONS * hidden,
        "point_head": sum(math.prod(s) for s in expected.values()),
    }


def load_tokenizer(root: Path) -> tuple[Any, int]:
    """The package tokenizer as training's Transformers built it, and its pad token ID.

    Qwen3.5's own tokenizer class (``Qwen3_5Tokenizer``, Transformers 5.27) pre-tokenizes with the
    ``pretokenize_regex`` of ``tokenizer_config.json`` (Qwen2's pattern plus combining marks) followed by the
    byte-level step; Qwen2 classes are built as decision3 builds them.
    """
    from tokenizers import Regex, Tokenizer, pre_tokenizers

    config = read_json(root / "tokenizer_config.json", mapping=True)
    kind = config.get("tokenizer_class")
    if kind in ("Qwen2Tokenizer", "Qwen2TokenizerFast"):
        from ..decision3 import prompt

        return prompt.load_tokenizer(root)
    if kind != "Qwen3_5Tokenizer":
        raise PackageError(f"unsupported tokenizer class {kind!r}")
    if config.get("add_prefix_space") not in (None, False) or config.get(
        "add_bos_token"
    ) not in (None, False):
        raise PackageError("the tokenizer must not add a prefix space or a BOS token")
    pattern = config.get("pretokenize_regex")
    if not isinstance(pattern, str) or not pattern:
        raise PackageError(
            "tokenizer_config.json needs the pretokenize_regex of Qwen3_5Tokenizer"
        )
    backend = Tokenizer.from_file(str(root / "tokenizer.json"))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    pad = config.get("pad_token")
    pad = pad.get("content") if isinstance(pad, dict) else pad
    pad_id = backend.token_to_id(pad) if isinstance(pad, str) else None
    if pad_id is None:
        raise PackageError("the tokenizer has no pad token")
    return backend, pad_id


def check_chat_template(root: Path) -> None:
    digest = sha256_file(root / "chat_template.jinja")
    if digest not in CHAT_TEMPLATES:
        raise PackageError(
            f"chat_template.jinja (sha256 {digest[:12]}) is not a chat template the sky1 family renders"
        )


def model_identity(files: dict[str, str], decision_config: dict[str, Any]) -> str:
    fields = {
        key: decision_config[key] for key in INFERENCE_FIELDS if key in decision_config
    }
    blob = json.dumps(
        {"files": files, "decision": fields}, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def verify(root: Path) -> Sky1Package:
    """Check a package's files and shapes and hash everything the family loads; nothing is executed."""
    root = Path(root)
    decision = check_decision_config(read_json(root / CONFIG))
    config = check_config(read_json(root / "config.json"))
    schema_name = decision["schema_file"]
    schema = read_json(root / schema_name, mapping=True)
    if schema.get("schema") != decision["format"]:
        raise PackageError(
            f"{schema_name} is {schema.get('schema')!r}, the package was trained on {decision['format']!r}"
        )
    processor_file, processor = image_processor(root)
    weights = weight_files(root)
    second = (
        [POINT_HEAD_V2, POINT_HEAD_V2_CONFIG]
        if decision.get("point_readout") == "head_v2"
        else []
    )
    for name in second:
        if not (root / name).is_file():
            raise PackageError(f"point_readout head_v2 needs {name}")
    files = named_files(
        root, [*MODEL_FILES, schema_name, processor_file, *weights, *second]
    )
    counts, text_prefix, vision_prefix = tensor_groups(root, weights)
    text = config["text_config"]
    hidden = text.get("hidden_size")
    if type(hidden) is not int:
        raise PackageError("text_config needs hidden_size")
    heads = check_heads(root, hidden, int(decision["point_head"]["dim"]))
    image_token = decision.get("image_token_id", config.get("image_token_id"))
    if image_token != config.get("image_token_id"):
        raise PackageError(
            "decision_config.json and config.json name different image tokens"
        )
    limit = decision.get("max_length") or text.get("max_position_embeddings")
    if type(limit) is not int or limit < MIN_INPUT_TOKENS:
        raise PackageError("the package declares no usable input limit")
    identity = {name: digest for name, digest in files.items() if name != WEIGHT_INDEX}
    return Sky1Package(
        root=root,
        decision_config=decision,
        config=config,
        schema=schema,
        weights=weights,
        text_prefix=text_prefix,
        vision_prefix=vision_prefix,
        image_processor=processor,
        files_sha256=files,
        model_sha256=model_identity(identity, decision),
        parameters={**counts, **heads},
        max_input_tokens=limit,
    )
