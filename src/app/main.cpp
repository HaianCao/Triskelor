// triskelor - Qwen4 35B-A3B on the CPU, iGPU and NPU of a Ryzen AI laptop.
// Run without arguments for the options.
#include <cstdio>
#include <cstdlib>
#include <exception>

#include <windows.h>
#include <psapi.h>

#include "chat.h"
#include "eval.h"
#include "options.h"
#include "runtime.h"
#include "server.h"

namespace {

void print_peak_memory() {
  PROCESS_MEMORY_COUNTERS m{};
  m.cb = sizeof m;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m))
    std::printf("memory: peak working set %.2f GB, peak commit %.2f GB\n", m.PeakWorkingSetSize / 1e9,
                m.PeakPagefileUsage / 1e9);
}

int run(const xe::AppOptions& o) {
  xe::Runtime runtime(o);
  xe::Qwen4Model& model = runtime.model();
  switch (o.mode) {
    case xe::Mode::Serve: return xe::run_server(model, o.server);
    case xe::Mode::Chat: return xe::run_chat(model, o.server.chat);
    case xe::Mode::Perplexity: return xe::run_perplexity(model, o);
    case xe::Mode::Generate: return xe::run_generate(model, o);
  }
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  // LLVM OpenMP: idle workers sleep after 1 ms instead of 200 ms, which leaves the power budget
  // of the chip to the iGPU and the busy cores. Must be set before the runtime starts.
  if (!std::getenv("KMP_BLOCKTIME")) _putenv_s("KMP_BLOCKTIME", "1");
  xe::AppOptions o;
  if (!xe::parse_options(argc, argv, o)) return o.exit_ok ? 0 : 2;
  try {
    const int rc = run(o);
    print_peak_memory();
    return rc;
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
