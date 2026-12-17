# Sky-1 on the native engine: a step's latency on one MI325X

The sky1 family serving the step-250 checkpoint of Sky-1's first training stage (Qwen3.5-9B with its vision
tower), measured against the Transformers baseline of
[`rocm-sky1-qwen3.5-9b-mi325x.md`](rocm-sky1-qwen3.5-9b-mi325x.md) at the same request shape.

- **Date:** 2026-12-18.
- **Machine:** one AMD Instinct MI325X (gfx942) in a Kubernetes pod with 8 CPUs.
- **Image:** `ghcr.io/vllm-project/semantic-router/vllm-sr-rocm@sha256:7930490bdff1…` (nightly 2026-12-11:
  PyTorch 2.12.0+git6bbd260, ROCm 7.2.3, Triton 3.7.0, `fla-core` 0.5.2, `causal-conv1d` 1.7.0), with the
  runtime of `feat/sky1-computer-use` at `0395577134` in place of the image's.
- **Serving:** `vllm-srun serve <package> --device rocm:0`, native engine, BF16, defaults otherwise (the result
  cache on; every request differs in its task text, so each one ran a forward).
- **Request:** a Sky-1 step on `/v1/systemone`: a 1920 x 1080 JPEG screenshot (resized as training resizes it to
  1344 x 736, 966 image tokens), the state with 20 elements and 5 apps, and the questions state, action, target
  (21 options), point and app, 2,124 input tokens; and one question alone (task_complete), 1,721 input tokens.
- **Method:** 5 warm-up requests, then 30 timed ones, sequential, from inside the pod. `compute_ms` is the
  runtime's own time on the device (the forward, the tower and the readouts); `client_ms` adds the HTTP request,
  the image decode and resize, tokenization and planning.

| Request | Input tokens | compute_ms p50 (p90) | client_ms p50 (p90) | Transformers forward p50 |
| --- | --- | --- | --- | --- |
| Step, 5 questions | 2,124 | 100.5 (103.2) | 124.3 (128.8) | 132 (134), 2,122 tokens |
| One question | 1,721 | 87.3 (88.3) | 111.1 (112.1) | |

The step's device time is 0.76 times the Transformers forward at the same shape, with the readouts included.

Kernels the ROCm accelerator selected on gfx942 (`KernelSet.describe`): the chunked gated delta rule from FLA
(`fla`), the causal convolution from `causal-conv1d`, the gated-delta preparation, RMSNorm with the residual,
the gated RMSNorm, the attention preparation, rotary, sigmoid gate and SiLU product as the fused gfx942 Triton
kernels; attention (SDPA), linear layers and the final RMSNorm run PyTorch's own operators. No Gated DeltaNet
slot falls back to the pure-PyTorch reference in this image.
