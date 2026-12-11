// eval.h - the non-interactive modes: greedy generation from token ids and perplexity.
#pragma once

#include "options.h"

namespace xe {

// Runs o.ids, then o.decode greedy tokens, and prints them. With o.dump the traced tensors are
// written in the layout of tools/ref_model.py (compare with tests/python/compare_golden.py).
int run_generate(Qwen4Model& model, const AppOptions& o);

// Perplexity over each file of o.ppl_files. Writes <name>.nll.npy, .top1.npy and .lp.npy (and
// .hid.npy) to o.ppl_out, as tools/ppl_ref.py does for the reference model.
int run_perplexity(Qwen4Model& model, const AppOptions& o);

}  // namespace xe
