"""Remote System One APIs as the Dashboard connects them, one per protocol.

/native     vllm-sr/5.0, as `vllm-sr serve` speaks it: POST /native/v1/systemone
            for one request and POST /native/v1/systemone/batch for several, and a
            models listing whose entries carry their cards.
/gateway    the same API behind a gateway that takes the key in X-Gateway-Key,
            bare, instead of Authorization: Bearer.
/standard   the published standard, systemone/0.2: one request per call, the
            standard question types only, no options, roles or batches, and a
            listing without cards. A field the standard doesn't define is refused
            with 422, as the published API refuses it.

Each API lists its models at GET <prefix>/v1/models, beside the endpoint. When
PROVIDER_MOCKER_SYSTEMONE_KEY is set, every call must carry it; a call without it
gets 401. The answers run no model: a choice picks the option whose words the
state shares most, and a noul is likely when the state reads as engineering work.
"""

import os
import re
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

KEY_ENV = "PROVIDER_MOCKER_SYSTEMONE_KEY"
GATEWAY_HEADER = "x-gateway-key"
NATIVE_MODELS = [
    {
        "name": "vllm-sr/vela3-mini",
        "description": "Vela 3 Mini: choice, noul, score, set and span questions over text, images and video.",
        "release_date": "2026-11-20",
        "card": {
            "question_types": ["choice", "noul", "score", "set", "span"],
            "presets": ["jailbreak", "pii"],
            "modalities": ["text", "image", "video"],
            "limits": {"max_input_tokens": 32768},
        },
    },
    {
        "name": "vllm-sr/d3-flash",
        "description": "Decision 3 Flash: fast choice, noul and score questions over text.",
        "release_date": "2026-10-02",
        "card": {
            "question_types": ["choice", "noul", "score"],
            "presets": [],
            "modalities": ["text"],
            "limits": {"max_input_tokens": 32768},
        },
    },
]
STANDARD_MODELS = [
    {
        "name": "acme/decider-1",
        "description": "A hosted decision model.",
        "release_date": "2026-09-01",
    },
    {
        "name": "acme/decider-1-lite",
        "description": "A smaller, faster hosted decision model.",
        "release_date": "2026-09-01",
    },
]
STANDARD_FIELDS = {"model", "state", "questions", "assets"}
STANDARD_TYPES = {"choice", "noul", "score", "box"}
NATIVE_TYPES = STANDARD_TYPES | {"set", "span", "track"}
ENGINEERING = re.compile(
    r"\b(fix|bug|error|deploy|code|test|build|refactor|service|http|stack|crash)\w*\b",
    re.IGNORECASE,
)
WORD = re.compile(r"[a-z0-9]+")
CHOSEN = 0.86

router = APIRouter()


def error(status: int, detail: Any, code: str | None = None) -> JSONResponse:
    content = {"detail": detail}
    if code:
        content["code"] = code
    return JSONResponse(status_code=status, content=content)


def refused(request: Request, gateway: bool) -> JSONResponse | None:
    key = os.getenv(KEY_ENV)
    if not key:
        return None
    if gateway:
        sent = request.headers.get(GATEWAY_HEADER, "")
    else:
        sent = request.headers.get("authorization", "")
        sent = sent[len("Bearer ") :] if sent.startswith("Bearer ") else ""
    if sent == key:
        return None
    return error(401, "the key is missing or wrong", "unauthorized")


def as_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return " ".join(as_text(value) for value in state.values())
    if isinstance(state, list):
        return " ".join(as_text(value) for value in state)
    return ""


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def answer(question: dict, text: str) -> dict:
    kind = question.get("type")
    if kind == "choice":
        criteria = question.get("criteria") or {}
        keys = list(criteria)
        said = words(text)
        overlap = [len(said & words(f"{key} {criteria[key] or ''}")) for key in keys]
        chosen = keys[overlap.index(max(overlap))]
        rest = (1 - CHOSEN) / max(1, len(keys) - 1)
        probabilities = {key: (CHOSEN if key == chosen else rest) for key in keys}
        return {
            "type": "choice",
            "choice": chosen,
            "confidence": CHOSEN,
            "probabilities": probabilities,
        }
    if kind == "noul":
        return {"type": "noul", "noul": 0.85 if ENGINEERING.search(text) else 0.15}
    if kind == "score":
        levels = question.get("criteria") or ["low", "high"]
        middle = len(levels) // 2
        return {
            "type": "score",
            "score": float(middle),
            "confidence": 0.7,
            "legend": {str(index): level for index, level in enumerate(levels)},
            "probabilities": {
                str(index): (0.7 if index == middle else 0.3 / max(1, len(levels) - 1))
                for index in range(len(levels))
            },
        }
    if kind == "set":
        return {"type": "set", "selected": [], "probabilities": {}}
    if kind == "span":
        return {"type": "span", "spans": []}
    return {"type": kind, "error": "unsupported_question"}


def respond(model: str, body: dict, types: set[str]) -> dict | JSONResponse:
    questions = body.get("questions")
    if "state" not in body or not isinstance(questions, dict) or not questions:
        return error(422, [{"loc": ["body", "questions"], "msg": "field required"}])
    for name, question in questions.items():
        if not isinstance(question, dict) or question.get("type") not in types:
            return error(
                422,
                [
                    {
                        "loc": ["body", "questions", name],
                        "msg": "unsupported question type",
                    }
                ],
            )
    text = as_text(body["state"])
    return {
        "model": model,
        "answers": {name: answer(q, text) for name, q in questions.items()},
        "usage": {"input_tokens": len(text) // 4 + 1, "output_tokens": len(questions)},
    }


def served(models: list[dict], name: Any) -> bool:
    return any(model["name"] == name for model in models)


async def read_json(request: Request) -> dict | None:
    try:
        body = await request.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


async def native(request: Request, gateway: bool):
    if response := refused(request, gateway):
        return response
    body = await read_json(request)
    if body is None:
        return error(400, "the body is not a JSON object", "invalid_request")
    if not served(NATIVE_MODELS, body.get("model")):
        return error(404, "this API serves no such model", "model_not_found")
    return respond(body["model"], body, NATIVE_TYPES)


async def native_batch(request: Request, gateway: bool):
    if response := refused(request, gateway):
        return response
    body = await read_json(request)
    requests = (body or {}).get("requests")
    if not isinstance(requests, dict) or not requests:
        return error(400, "a batch takes named requests", "invalid_request")
    if not served(NATIVE_MODELS, body.get("model")):
        return error(404, "this API serves no such model", "model_not_found")
    responses = {}
    for name, entry in requests.items():
        answered = respond(
            body["model"], entry if isinstance(entry, dict) else {}, NATIVE_TYPES
        )
        if isinstance(answered, JSONResponse):
            return answered
        responses[name] = answered
    return {"model": body["model"], "responses": responses}


@router.get("/native/v1/models")
async def native_models(request: Request):
    return refused(request, False) or {"models": NATIVE_MODELS}


@router.post("/native/v1/systemone")
async def native_systemone(request: Request):
    return await native(request, False)


@router.post("/native/v1/systemone/batch")
async def native_systemone_batch(request: Request):
    return await native_batch(request, False)


@router.get("/gateway/v1/models")
async def gateway_models(request: Request):
    return refused(request, True) or {"models": NATIVE_MODELS}


@router.post("/gateway/v1/systemone")
async def gateway_systemone(request: Request):
    return await native(request, True)


@router.post("/gateway/v1/systemone/batch")
async def gateway_systemone_batch(request: Request):
    return await native_batch(request, True)


@router.get("/standard/v1/models")
async def standard_models(request: Request):
    return refused(request, False) or {"models": STANDARD_MODELS}


@router.post("/standard/v1/systemone")
async def standard_systemone(request: Request):
    if response := refused(request, False):
        return response
    body = await read_json(request)
    if body is None:
        return error(400, "the body is not a JSON object")
    extra = sorted(set(body) - STANDARD_FIELDS)
    if extra:
        return error(
            422,
            [
                {
                    "loc": ["body", field],
                    "msg": "extra fields not permitted",
                    "type": "extra",
                }
                for field in extra
            ],
        )
    if not served(STANDARD_MODELS, body.get("model")):
        return error(404, "this API serves no such model")
    return respond(body["model"], body, STANDARD_TYPES)
