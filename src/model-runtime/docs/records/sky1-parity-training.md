# Sky-1: the sky1 family's answers against training's own evaluation code

Whether the runtime reproduces what training measures: the same requests answered by the sky1 family (native
engine) and by training's evaluation code on Transformers, on one GPU.

- **Date:** 2026-12-18.
- **Package:** Sky-1's first training stage at step 250 (Qwen3.5-9B with its vision tower, the 255-code
  readout and the point head; `sky1-decision-v0.2`).
- **Machine and image:** one AMD Instinct MI325X (gfx942); the image and runtime of
  [`rocm-sky1-native-mi325x.md`](rocm-sky1-native-mi325x.md).
- **Runtime side:** `POST /v1/systemone` with each request in the schema's wire format (the screenshot as base64
  PNG), BF16, defaults otherwise.
- **Reference side:** Transformers 5.27.0 (`Qwen3_5ForConditionalGeneration`, BF16, SDPA, no hub kernels) with
  training's own rendering, answer markers and readouts: the chat template applied by Transformers' tokenizer,
  the image placeholder expanded as Qwen's processor expands it, the codes read from the language model's logits
  at each marker and the point head on the final hidden states, as training's evaluator reads them. Pixel values
  come from the runtime's replica of Qwen's image processor, which its tests compare with the recorded
  Transformers output (torchvision, which Transformers' processor needs, does not load against this image's
  PyTorch build).
- **Requests:** six steps on three 1280 x 800 desktop screenshots of a test VM: state, action, target (10
  options) and point; state, action, point and app (5 options); state, action and point with a subgoal to type;
  type_now alone; task_complete alone; scroll alone (14 answers).

| Request | Input tokens (runtime / reference) | Answers | Largest difference |
| --- | --- | --- | --- |
| state, action, target, point | 1,655 / 1,655 | same | target p 0.0077; point 0.19 grid units |
| state, action, point, app | 1,409 / 1,409 | same | action p 0.0016; point 0.05 grid units |
| state, action, point (typing subgoal) | 1,385 / 1,385 | same | point 0.09 grid units |
| type_now | 1,160 / 1,160 | same | 0.0000 |
| task_complete | 1,125 / 1,125 | same | p 0.0114 |
| scroll | 1,189 / 1,189 | same | p 0.0016 |

All 14 answers agree (every code, and every point in the same cell), and every request tokenizes to the same
length. The largest probability difference is 0.0114 (median 0.0000), and the largest point difference is under
0.2 units on the 0-1000 grid (point confidences within 0.02): the rounding of the native engine's fused BF16 kernels against Transformers'
own Qwen3.5 code.
