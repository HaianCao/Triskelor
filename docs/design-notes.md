# Design notes

Short record of what was tried, so it is not tried again by accident. All numbers are from the test machine.

## What paid off

- **Overlapping the NPU with the CPU and the SSD** rather than speeding up any one of them.
- **Software prefetch in the CPU GEMV** two block rows ahead: from 9 to 24 GB/s per thread.
- **LLVM OpenMP with a 1 ms block time.** Spinning idle threads take power from the iGPU and NPU: a 2k-token prefill went from 10.7 s to 8.0 s.
- **DXC (Shader Model 6) instead of FXC** for the shaders: about 3× faster, because FXC puts register arrays in scratch memory.
- **Importance-matrix quantization** with groups of 64: 4.5 bits with quality close to much larger formats.
- **int8 K/V cache:** half the memory for +0.16% perplexity and no speed change.
- **Drafting only when the MTP is confident,** which made speculative decoding worthwhile under sampling too.

## What did not

- **Splitting dense matrix-vector products between CPU and NPU.** Both read the same memory; together they reach 58–65 GB/s, and the split was at best 7% slower.
- **Six or four NPU columns instead of five** for experts at decode: within noise.
- **Guessing the experts two layers ahead:** it missed 4–9%, and reading them all cost less.
- **A vision encoder on the NPU:** only 1–12% faster than the CPU, not worth a second code path.

## Pitfalls

- The NPU and iGPU share a memory budget. Past it the iGPU resets silently and replies become garbage.
- Reusing a conversation's state is not bit-identical to a fresh run, because the prompt is then split into different chunks. The server reuses state only when a request asks for it (`cache_prompt`, `cache_prefix`).
- The NPU path is not deterministic (which experts run where depends on the cache). Compare bits on the CPU path.
