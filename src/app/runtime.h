// runtime.h - builds the engine on this machine's three processors: loads the model, sizes the
// expert cache, and hands work to the NPU (experts, dense prefill) and the iGPU (lm_head, GDN
// recurrence, QSA attention). Whatever is missing or fails to start runs on the CPU.
#pragma once

#include <memory>

#include "options.h"

namespace xe {

class Runtime {
 public:
  explicit Runtime(const AppOptions& o);
  ~Runtime();  // prints the expert cache statistics
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  Qwen4Model& model();

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xe
