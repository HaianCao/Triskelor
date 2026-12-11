# Performance

## Test machine

Ryzen AI 7 350 (8 cores, XDNA2 NPU), Radeon 860M, 32 GB LPDDR5X, Windows 11, on mains power with the "Best performance" plan and `xrt-smi configure --pmode turbo`. Do not benchmark while other heavy work runs; ±3% between runs is normal.

## Speed and memory by context length

![Triskelor decode throughput](../assets/perf-decode.svg)

![Triskelor server RAM footprint](../assets/perf-memory.svg)

Server with `--mtp --max-ctx N`, each size in its own run, prompts of generated records, 256 tokens generated, rate measured after the first sixteenth.

| max-ctx | prompt tokens | expert slots | prefill | decode | decode with MTP | private memory | peak working set |
|---|---|---|---|---|---|---|---|
| 32k | 30,084 | 7281 | 119 s (254 tok/s) | 19.2 | 26.3 | 15.15 GB | 15.76 GB |
| 64k | 62,630 | 7281 | 254 s (246 tok/s) | 18.1 | 25.7 | 15.58 GB | 16.45 GB |
| 128k | 127,593 | 7281 | 565 s (226 tok/s) | 16.8 | 23.4 | 16.42 GB | 17.25 GB |
| 256k | 257,470 | 6530 | 1257 s (205 tok/s) | 14.6 | 19.5 | 17.01 GB | 17.90 GB |

The server uses 14.05 GB at start. The cache grows by about 12.9 KB per token actually held, so a large `--max-ctx` costs nothing for short chats until it forces fewer expert slots (above about 150k).

## Memory limits

NPU and iGPU buffers share about half of the system RAM (16.48 GB here). Measured: with 12.9 GB of expert slots, 2.5 GB of iGPU buffers works and 2.9 GB resets the device. The slot count is computed as

```
slots = (budget - 1.3 GB - 0.5 GB - 11.9 KB * max_ctx - 0.2 GB if the iGPU computes the output head) / expert bytes
```

capped at 7281 (three NPU weight buffers under 4 GB each). `--npu-slots` above that is reduced with a message.

## Quality

| | against bf16 |
|---|---|
| 4.5-bit experts and dense weights, 4-bit n-gram | perplexity +2.4% |
| int8 K/V instead of bf16 (9k tokens) | perplexity +0.16%, top-1 agreement 94.6%, median KL 0.0027 |

`--kv16` restores bf16 K/V. `tools\ppl_ref.py` and `tools\ppl_compare.py` reproduce the comparisons.

## Environment switches

| variable | effect |
|---|---|
| `XE_NO_IGPU`, `XE_NO_IGPU_GDN`, `XE_NO_IGPU_QSA` | keep all, the recurrence, or the attention off the iGPU |
| `XE_NO_NPU_PREFILL`, `XE_NO_NPU_GEMM`, `XE_NO_NPU_HC`, `XE_NPU_ONE_X`, `XE_PF1` | turn off or swap NPU designs |
| `XE_PIN`, `XE_PIN_N`, `XE_NO_PRELOAD` | list and number of pinned experts; do not read them at start |
| `XE_KV_INIT` | initial K/V capacity in tokens |
| `XE_GPU_MEM` | print the iGPU memory budget at start |
| `XE_API_KEY` | server API key |
| `XE_IMATRIX`, `XE_IMATRIX_DENSE` | collect importance matrices (export) |
| `XE_CHAT_DUMP` | write the token sequence of a chat, for the template check |
| `XE_CHAT_PROF`, `XE_VISION_PROF` | timing breakdowns |
