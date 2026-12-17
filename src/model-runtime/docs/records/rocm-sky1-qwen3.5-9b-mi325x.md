# Sky-1 step request: prefill latency of Qwen3.5-9B on one MI325X

The picked Sky-1 base (Qwen3.5-9B, with speech recognised in front, so no audio input) through
`tools/sky1_bench.py`. The step request of schema `sky1-decision-v0.2` is rendered exactly as training renders
it: the system turn, the screenshot, and the state with 20 elements (training's element cap), recent actions and
6 apps. The questions are state, action, target (21 options), point and app, then the generation prompt and 5
answer markers. One forward of the base `Qwen/Qwen3.5-9B` checkpoint in Transformers, prefill only, then the
code readout at every marker and a point head (random weights: cost, not answers) over the screenshot's image
tokens.

Setup: one AMD Instinct MI325X, `torch 2.14.0+rocm10.1.0`, `transformers 5.27.0`, bf16 weights, SDPA attention.
The Gated DeltaNet layers run Transformers' own implementation; no compilation or graph capture. The screenshot
is 1920x1080, resized by the processor to a pixel budget at 32 x 32 pixels a token. Batch 4 means four copies of
the request in one forward. Times are milliseconds over 20 repeats after 3 warm-ups. The raw rows are in
`rocm-sky1-qwen3.5-9b-mi325x.json`.

| Pixel budget | Image tokens | Batch | Tokens | Forward p50 | Forward p90 | With readouts p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 1,024,000 (training's) | 966 | 1 | 2,122 | 132.4 | 133.7 | 133.0 |
| 1,024,000 | 966 | 4 | 2,122 | 454.1 | 484.8 | 454.6 |
| 784,000 | 720 | 1 | 1,876 | 114.1 | 114.8 | 114.7 |
| 784,000 | 720 | 4 | 1,876 | 385.7 | 386.7 | 386.3 |
| 439,040 | 405 | 1 | 1,561 | 90.5 | 92.9 | 91.0 |
| 439,040 | 405 | 4 | 1,561 | 293.9 | 295.3 | 294.7 |

Reading:

- At training's screenshot budget (about 1,000 image tokens) and element cap, one step with every question in one
  prefill pass takes 132 ms. The readouts add under 1 ms.
- That is 0.72 times Gemma-4-12B's time at a similar image budget (`rocm-sky1-gemma4-12b-mi325x.md`: 242 ms at
  1,100 image tokens, though with a 40-element state).
- Four requests in one forward take 3.4 times as long as one.
- A generative System 1 that writes action lines took a median of 517 ms of model time per step in production use on
  2026-12-17.

This is a plain Transformers forward. The family's engine path, the native engine's Qwen3.5 model as Decision 3.0
runs it (the pinned FLA kernel choices for the Gated DeltaNet layers, fused kernels, graph capture where it
applies, and a prefix for the follow-up request on the same state), gets its own record. That record also checks
where the ROCm Gated DeltaNet kernels fall back to PyTorch.
