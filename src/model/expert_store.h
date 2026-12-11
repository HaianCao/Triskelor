// expert_store.h - the routed experts in RAM = a fixed set of slots, filled from
// experts.bin with unbuffered asynchronous reads (no page cache: the slots are the only copy).
//
// The slots are given by the owner: plain memory (CPU only) or the NPU's buffers (NpuFfn), so
// the CPU and the NPU read the same copy. Clock replacement; a slot is never evicted while it
// is pinned (the last acquire() batch) or while its read is in flight.
// Expert (layer, e) is at ((layer * experts) + e) * expert_bytes of the file; expert_bytes
// and the slot addresses must be multiples of 4096 (unbuffered I/O).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "moe.h"

namespace xe {

struct ExpertStoreStats {
  long long hits = 0, misses = 0;           // acquire(): resident, read on demand
  long long prefetched = 0, pf_hits = 0;    // prefetch reads issued; acquires served by one
  long long pf_late = 0;                    // ... of which still in flight at acquire
  double wait_us = 0;                       // acquire() waiting for reads
  long long bytes = 0;                      // read from the file
};

class ExpertStore : public ExpertSource {
 public:
  struct Slots {
    int count = 0;
    std::function<uint8_t*(int)> ptr;   // host address of slot s
    std::function<void(int)> flush;     // after a slot was filled (NPU cache sync); may be empty
  };
  // slots.count == 0: allocate `fallback_slots` slots of plain memory.
  ExpertStore(const std::string& experts_bin, int layers, int experts_per_layer, size_t expert_bytes, Slots slots,
              int fallback_slots = 0);
  ~ExpertStore() override;

  // Make n experts of a layer resident and pin them until the next acquire(); slot ids and/or
  // addresses out (either may be null). Waits for their reads.
  void acquire(int layer, const int* ids, int n, int* slots, const uint8_t** ptrs);
  // Like acquire() but without waiting: ready[i] tells whether expert i can be read now;
  // wait_slot() waits for one (slots[] out is required).
  void acquire_nowait(int layer, const int* ids, int n, int* slots, const uint8_t** ptrs, bool* ready);
  void wait_slot(int slot);
  // Start reading experts that are not resident; returns at once.
  void prefetch(int layer, const int* ids, int n, bool keep = false);

  const uint8_t* expert(int layer, int e) override;  // acquire of one (pins only it)
  void acquire(int layer, const int* ids, int n, const uint8_t** ptrs) override { acquire(layer, ids, n, nullptr, ptrs); }
  void prefetch_hint(int layer, const int* ids, int n, bool keep = false) override { prefetch(layer, ids, n, keep); }

  int slots() const;
  // Experts never evicted once resident (keys layer * experts + e). preload_sticky() reads the
  // ones not resident now and waits.
  void set_sticky(const int* keys, int n);
  void preload_sticky();
  int sticky_count() const;
  void set_max_freq(int f);
  void set_read_parts(int n);  // split each expert read into n concurrent reads (1..8, default 1)
  void set_low_priority_prefetch(bool on);  // prefetch reads with the low I/O priority hint (default off)
  bool low_priority_ok = false;  // prefetch handle got the low I/O priority hint  // replacement: 1 = clock (~LRU); > 1 = GCLOCK, frequent experts stay longer
  ExpertStoreStats stats;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xe
