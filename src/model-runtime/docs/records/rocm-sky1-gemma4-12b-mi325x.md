# Sky-1 step request: prefill latency of Gemma-4-12B on one MI325X

What a Sky-1 decision step costs before the `sky1` family and its engine path exist: `tools/sky1_bench.py`
renders a step request of schema `sky1-decision-v0.2` exactly as training does: the system turn, the
screenshot, an optional audio clip, and the state with 40 elements, recent actions and 6 apps. The questions
are state, action, target (41 options), point and app, each with its options under answer codes, then the
generation prompt and 5 answer markers. It runs one forward of the base `google/gemma-4-12B-it` checkpoint in
Transformers, prefill only, and then the readouts the family runs: the code readout at every marker and a point
head (random weights, so this measures cost, not answers) over the screenshot's image tokens.

Setup: one AMD Instinct MI325X, `torch 2.14.0+rocm10.1.0`, `transformers 5.27.0`, bf16 weights, SDPA attention
(the audio tower eager), no compilation or graph capture. Batch 4 means four copies of the request in one
forward. Times are milliseconds over 20 repeats after 3 warm-ups. The raw rows are in
`rocm-sky1-gemma4-12b-mi325x.json`.

| Screenshot budget | Audio | Batch | Tokens | Image tokens | Forward p50 | Forward p90 | With readouts p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 560 | none | 1 | 2,399 | 527 | 183.0 | 186.1 | 183.5 |
| 560 | none | 4 | 2,399 | 527 | 610.9 | 612.3 | 611.7 |
| 560 | 5 s | 1 | 2,526 | 527 | 210.1 | 211.4 | 210.7 |
| 560 | 5 s | 4 | 2,526 | 527 | 661.1 | 664.2 | 661.9 |
| 1,120 | none | 1 | 2,972 | 1,100 | 242.3 | 243.5 | 243.1 |
| 1,120 | none | 4 | 2,972 | 1,100 | 783.7 | 784.7 | 784.4 |
| 1,120 | 5 s | 1 | 3,099 | 1,100 | 249.9 | 251.1 | 250.8 |
| 1,120 | 5 s | 4 | 3,099 | 1,100 | 827.2 | 877.8 | 828.1 |

Reading:

- One step, with every question of the step answered in one prefill pass, takes 0.18 s at the 560 budget and
  0.24 s at 1,120. The readouts add under 1 ms.
- A 5 s audio clip adds 127 tokens, and 27 ms at 560 (8 ms at 1,120).
- Four requests in one forward take 3.3 times as long as one, so batching buys little at this size on this
  path.
- The step's text is most of its tokens here (about 1,870 of 2,399 at 560), driven by the 40-element list and the
  target question's 41 options. Training's average request is about 920 tokens on Gemma. Fewer elements, or the
  state-once layout that the decision families use for a request's follow-up questions, shortens the forward.
- For comparison, a generative System 1 that writes action lines took a median of 517 ms of model time per step
  in production use on 2026-12-17.

This is a plain Transformers forward. The family's engine path (fused kernels, graph capture, a prefix cache
for the follow-up request on the same state) is expected to be faster, and gets its own record when it runs.
