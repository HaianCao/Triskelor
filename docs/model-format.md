# Model format (`.myllm`)

A model is a directory. Every part is aligned to 4 KiB so it can be mapped or read unbuffered.

![.myllm disk footprint and q4nx block layout](../assets/model-layout.svg)

| file | content | size |
|---|---|---|
| `header.json` | model config, tensor table (`file`, `offset`, `nbytes`, `format`, `shape`, `group`), file sizes | ~180 KB |
| `experts.bin` | 40 × 256 experts, q4nx, groups of 64 (4.5 bits) | 18.1 GB |
| `core.g64.bin` | dense weights (q4nx), router and small gates (bf16) | 1.4 GB |
| `embed.bin` | token embedding, bf16, one 4 KiB row per token | 1.0 GB |
| `ngram.nl4.bin` | n-gram table, 4-bit codes into a 16-entry codebook plus a bf16 scale per row | 10.6 GB |
| `mtp.bin`, `mtp_experts.bin` | multi-token-prediction layer | 0.5 GB |
| `vision.bin`, `vision.json` | vision encoder, bf16 | 0.9 GB |
| `tokenizer.json` | byte-level BPE vocabulary and merges | ~13 MB |

Expert `(layer, e)` starts at `(layer * 256 + e) * expert_bytes` and holds gate, up and down matrices back to back (1,769,472 bytes with groups of 64). The engine checks file sizes, not checksums.

## q4nx blocks

A block covers 32 output rows × 256 inputs. A weight is `min + scale * code` with unsigned 4-bit codes; a matrix `[N][K]` is stored block by block in `(n, k)` order.

| group | block size | scales and mins (bf16) | codes |
|---|---|---|---|
| 32 | 5120 B | `[8][32]` | from byte 1024 |
| 64 | 4608 B | `[4][32]` | from byte 512 |

Scales and minima are chosen with an importance matrix: the mean squared activation of each input column, collected from real text.

## n-gram table

Each row is 66 bytes: 64 bytes of 4-bit codes (element `2j` in the low nibble) and a bf16 scale; the value is `codebook[code] * scale`. 62 rows fit in a 4 KiB page. The engine also reads int8 and bf16 tables.

## Exporting from the bf16 checkpoint

The tools only read safetensors; they run none of the code shipped in the model repository. From the repository root:

```powershell
# 1. Base export (with MTP head)
.\.venv\Scripts\python tools\export_weights.py <checkpoint> <base> --check --mtp

# 2. Collect expert importance matrix on CPU
$env:XE_IMATRIX = "imatrix_experts.bin"
.\build\triskelor.exe <base> --ppl <ids...> --chunk 512

# 3. Re-quantize experts to 4.5-bit (group 64); add --mtp for MTP experts
.\build\requant_experts.exe <checkpoint> <base> <out> --bits 4 --group 64 --pack 64 --imatrix imatrix_experts.bin

# 4. Collect dense importance matrix on CPU
Remove-Item Env:XE_IMATRIX
$env:XE_IMATRIX_DENSE = "imatrix_dense.bin"
$env:XE_NO_IGPU = "1"
.\build\triskelor.exe <out> --ppl <ids...> --chunk 512

# 5. Re-quantize dense weights (group 64)
.\.venv\Scripts\python tools\requant_dense.py <checkpoint> <out> --imatrix imatrix_dense.bin

# 6. Compress n-gram table to 4-bit codebook
.\.venv\Scripts\python tools\requant_ngram.py <checkpoint> <out>

# 7. Export bf16 vision encoder
.\.venv\Scripts\python tools\export_vision.py <checkpoint> <out>
```

Steps 3, 5 and 6 write updated headers next to `header.json`. Merge them, then check perplexity before replacing the old header.
