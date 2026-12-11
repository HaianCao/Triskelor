# Architecture

## The model

Qwen4-35B-A3B has 40 layers. Each layer is an attention block followed by a sparse MoE block:

- 30 layers use **gated DeltaNet** (linear attention with a recurrent state), 10 use **Qwen sparse attention** (QSA), in the pattern three DeltaNet, one QSA.
- Every MoE block has 256 experts of which 8 run per token, plus one shared expert.
- Layers are joined by **hyper-connections** (four residual streams), and layer 2 adds a hashed **n-gram embedding** (PLE) of 160 million rows.

About 3 billion parameters take part in each token. At 4.5 bits that is roughly 1.7–1.9 GB read per token, so memory bandwidth bounds decoding speed.

## Who does what

![Triskelor hardware execution swimlane](../assets/architecture-swimlane.svg)

| work | decode (one token) | prefill (a prompt chunk) |
|---|---|---|
| routed experts | NPU (5 per layer) + CPU (3) | NPU, 8 experts × 64 tokens per call |
| dense projections | CPU | NPU |
| DeltaNet recurrence | CPU | iGPU |
| sparse attention | CPU | iGPU for selective queries, CPU for the dense head of a prompt |
| output head | iGPU + CPU, split by measured speed | iGPU + CPU |
| n-gram rows | read from SSD, prefetched | same |

The overlap matters more than any single kernel: while the NPU runs its experts, the CPU computes the shared expert and the remaining experts, and the next layer's reads are already in flight.

## Expert cache

`src/model/expert_store.*` keeps expert weights in slots that are the NPU's own buffers, so the CPU and the NPU read one copy.

- Replacement is GCLOCK; the most used experts are pinned.
- After routing a layer, the next layer's router is applied to the same input and its top experts are read ahead.
- Reads are unbuffered and asynchronous; a layer starts on the experts already resident and waits for the others only when it needs them.

At 7,281 slots the hit rate is about 99%, and waiting for the SSD is a few milliseconds per token.

## Shared memory budget

The NPU buffers and the iGPU buffers come out of one budget, about half of the RAM (16.5 GB on the tested machine). Exceeding it resets the iGPU device and the output turns to garbage, with no error at the time of allocation. `src/app/runtime.cpp` therefore sizes the expert cache from `--max-ctx`.

## Sparse attention

Each query selects up to 2,048 earlier tokens: the highest scoring groups of four by a compressed indexer, plus a recent tail. Indexer scores are computed on the iGPU, the top-k selection on the CPU, then the attention on the iGPU over a K/V cache that lives in memory both can address. K/V rows are stored as int8 with one scale per row.

## State and speculation

- The model state is the KV cache (grows with the tokens actually present), about 2 MB of recurrent state per DeltaNet layer, and the n-gram history.
- A `Snapshot` records positions and recurrent state, which lets the server return to an earlier point of a conversation.
- With `--mtp`, up to three drafts from the multi-token-prediction head are verified in one pass of the main model and accepted with probability min(1, p/q), so the output distribution is unchanged.
