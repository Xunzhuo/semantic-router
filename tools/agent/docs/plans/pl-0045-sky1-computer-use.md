# Sky-1: a computer-use decision model in the model runtime

Status: in progress on `feat/sky1-computer-use`. Increments below are checked off as they land.

## Outcome and scope

Sky-1 is the decision model behind a computer-use harness's System 1. One prefill pass answers the
questions of a step: what to do now, which action, which element or which point on the screen, which app, and,
when speech came in, whether it was meant for the agent. Nothing is generated. Text to type comes from the
harness's planner, and the harness turns answers into actions. The model runtime serves it at
`POST /v1/systemone`.

The contract is one JSON file that training, this runtime and the harness share: the schema
`sky1-decision-v0.x` (frozen at v0.2 for the first training stage). It fixes:

- the questions: types choice, noul, score and point, their instructions, and their options or where the
  request supplies them;
- the exact rendering of a request: system turn, screenshot, optional crop and audio, the state text, every
  question with its options under answer codes, the generation prompt, one answer marker per question;
- the readouts: a 255-way code readout at each marker, and a point head over the screenshot's image tokens
  (patch probabilities plus an offset inside the best patch);
- the wire format of a request (`schema`, `media`, `state`, `questions` by name) and of its answers (`code`,
  `key`, `p`, `top` for code questions; `x`, `y`, `grid_x`, `grid_y`, `confidence` for points).

A package is the fine-tuned backbone checkpoint plus `readout.safetensors` (the output rows of the 255 answer
codes), `point_head.safetensors`, `decision_config.json` and the schema file it was trained with. The backbone
is Qwen3.5-9B with speech recognised in front (picked 2026-12-18); Gemma-4-12B stays a later option.

Out of scope: training and the harness (both outside this repository),
and generative serving of the same backbone.

## Design

- **Request form.** A request whose `schema` names `sky1-decision-v0.x` is read by its own reader into the
  runtime's internal form: the screenshot (and crop) as images, audio as a new media item, the state, and the
  named questions expanded from the package's schema. The point question type is added to the internal form and
  to the contract (`vllm_srun/api/openapi.yaml` first, then the server, the contract tests and the generated Go
  client, as the runtime's `AGENTS.md` requires). Requests of the System One schemas are unaffected.
- **Family `sky1`.** It owns:
  - package recognition and verification (`decision_config.json` format `sky1-decision-v0.x`, the head files,
    the schema file, the backbone checkpoint);
  - the rendering, byte-equal to training's;
  - the readouts and the answers.
  It hands the engine token IDs, image and audio inputs, and the positions to gather: the markers and the
  image tokens.
- **Engine path.**
  - A Qwen3.5-9B backbone runs on the native engine's Qwen3.5 model, which Decision 3.0 already uses with its
    vision tower.
  - A Gemma-4-12B backbone needs its vision and audio towers in an engine. The first path is Transformers'
    implementation behind the engine interface, gathering the final hidden states at the requested positions.
    Native kernels follow only where a record shows the gain.
  - The follow-up request on the same state (key, scroll, type_now, drag_end; about 10% of steps) is a prefix
    hit: the state-once layout or a prefix cache keeps it cheap.
- **Golden and records.** Golden requests per question type come from the package's evaluation split. Every
  default that can change answers gets an accuracy record under `src/model-runtime/docs/records/`.

## Increments

1. [x] Groundwork: the family's schema questions, training-exact rendering, code readout and point head, with
   unit tests (`tests/test_sky1_family.py`), ruff and `mypy --strict`.
2. [x] Baseline latency on one MI325X in Transformers, prefill only, one step request with every question in
   one pass, under 1 ms of readouts:
   - the picked base, Qwen3.5-9B: 132 ms at training's screenshot budget (966 image tokens, 20 elements)
     (`docs/records/rocm-sky1-qwen3.5-9b-mi325x.md`);
   - Gemma-4-12B: 183 ms at the 560 budget and 242 ms at 1,120 (`docs/records/rocm-sky1-gemma4-12b-mi325x.md`).
3. [x] Contract: the Sky-1 request and answer forms on `/v1/systemone` in `openapi.yaml`
   (`Sky1DecisionRequest`, `Sky1DecisionResponse`), the regenerated Go client and a contract test. Audio and
   the crop are named and refused until a package reads them.
4. [x] Package: `decision_config.json`, the head files and the schema verified as training writes them (no
   manifest: every loaded file is hashed and the identity derived from the digests); Qwen3.5's own tokenizer
   class; a tiny fixture writer (`vllm_srun/testing/sky1.py`).
5. [x] Engine path for the picked backbone: native Qwen3.5 with the vision tower, causal for a causal backbone;
   gathered hidden states at the markers and the image tokens.
6. [x] The loaded model on `/v1/systemone`: the Sky-1 reader (`api/schemas.py`), plan (render), run (one forward,
   readouts), finish (answers). Serving the first stage's step-250 checkpoint since 2026-12-18.
   Open: batching several requests in one forward, the follow-up prefix.
7. [ ] Golden answers from the first trained package; parity of answers with training's evaluator: 14 of 14
   answers agree on six requests with identical token counts (`docs/records/sky1-parity-training.md`). Open: the
   golden requests in the registry once a checkpoint is released.
8. [x] Latency record of the engine path on MI325X at the step request, batch 1: 100.5 ms p50 against 132 ms in
   Transformers, no Gated DeltaNet fallback (`docs/records/rocm-sky1-native-mi325x.md`). Open: the harness's
   concurrency.
9. [ ] End to end with the harness (System 1 as the decision model): OSWorld-lite paired against a generative
   System 1 and Holo-3.1-9B in the same harness.
