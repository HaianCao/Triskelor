// expert_store.cpp - see expert_store.h.
#include "expert_store.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace xe {

using clk = std::chrono::steady_clock;
constexpr int kMaxParts = 8;

struct ExpertStore::Impl {
  HANDLE file = INVALID_HANDLE_VALUE;      // demand reads
  HANDLE file_low = INVALID_HANDLE_VALUE;  // prefetch reads: I/O priority hint low
  int parts = 1;                           // concurrent reads per expert
  bool low_prefetch = false;               // issue prefetches on file_low
  int layers, epl;
  size_t eb;
  Slots slots;
  uint8_t* own = nullptr;  // fallback memory
  std::vector<int> slot_of;  // key -> slot or -1
  std::vector<uint8_t> sticky;  // key -> never evicted
  int n_sticky = 0;
  struct Slot {
    int key = -1;
    int freq = 0;             // GCLOCK: hits add 1 (up to max_freq), the hand takes 1
    bool pending = false;     // read in flight
    bool unflushed = false;   // read done, flush() not called yet
    bool prefetched = false;  // filled by prefetch, not acquired since
    bool keep = false;        // ... for a layer about to run: evict last
    long long pin = -1;       // epoch of the acquire that pinned it
    HANDLE h = INVALID_HANDLE_VALUE;  // handle the read was issued on
    OVERLAPPED ov[kMaxParts]{};
    bool done() const {
      for (const auto& o : ov)
        if (o.hEvent && !HasOverlappedIoCompleted(&o)) return false;
      return true;
    }
  };
  std::vector<Slot> s;
  int hand = 0, used = 0;
  int max_freq = 1;  // 1: plain clock
  long long epoch = 0;
  int cur_layer = -1;  // of the latest acquire: its experts go last (later batches of it need them)

  // ReadFile of 2 MB unbuffered costs ~80 us of CPU (locking the pages): an I/O thread calls it.
  // The slot state is set by the caller; the OVERLAPPED reads "in progress" until the read ends.
  struct Job {
    HANDLE h;
    uint8_t* dst;
    DWORD bytes;
    OVERLAPPED* o;
  };
  std::thread io;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Job> q;  // demand reads at the front, prefetches at the back
  bool stop = false;

  void io_loop() {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return stop || !q.empty(); });
        if (q.empty()) return;
        j = q.front();
        q.pop_front();
      }
      if (!ReadFile(j.h, j.dst, j.bytes, nullptr, j.o) && GetLastError() != ERROR_IO_PENDING) {
        j.o->Internal = ULONG_PTR(0xC0000001L);  // STATUS_UNSUCCESSFUL: GetOverlappedResult fails
        SetEvent(j.o->hEvent);
      }
    }
  }

  int evict_target() {
    const int n = int(s.size());
    if (used < n) return used++;
    for (int tries = 0; tries < 4 * n; ++tries) {
      Slot& c = s[hand];
      const int h = hand;
      hand = (hand + 1) % n;
      if (c.pending && c.done()) finish(h);  // a prefetch nobody used yet
      if (c.pending || c.pin == epoch || (c.key >= 0 && sticky[c.key])) continue;
      if (tries < 2 * n && (c.keep || (c.key >= 0 && c.key / epl == cur_layer))) continue;  // read for a coming layer, not used yet: last resort
      if (c.freq > 0) {
        --c.freq;
        continue;
      }
      if (c.key >= 0) slot_of[c.key] = -1;
      c.key = -1;
      return h;
    }
    throw std::runtime_error("ExpertStore: no slot to evict (all pinned or in flight)");
  }

  void issue(int slot, int key, ExpertStoreStats& st, bool low = false) {
    const bool low_q = low;  // a prefetch: behind the demand reads
    Slot& c = s[slot];
    c.key = key, c.freq = 1, c.pending = true, c.unflushed = true, c.prefetched = false, c.keep = false;
    slot_of[key] = slot;
    c.h = low && low_prefetch ? file_low : file;
    const size_t part = eb / parts;
    for (int i = 0; i < kMaxParts; ++i) {
      OVERLAPPED& o = c.ov[i];
      if (i >= parts) {  // unused: looks complete
        o.Internal = 0;
        continue;
      }
      const uint64_t off = uint64_t(key) * eb + i * part;
      ResetEvent(o.hEvent);
      o.Offset = DWORD(off), o.OffsetHigh = DWORD(off >> 32);
      o.Internal = ULONG_PTR(STATUS_PENDING);  // until the I/O thread has issued it and it ended
      const Job j{c.h, slots.ptr(slot) + i * part, DWORD(part), &o};
      std::lock_guard<std::mutex> lk(mu);
      if (low_q) q.push_back(j); else q.push_front(j);
    }
    cv.notify_one();
    st.bytes += eb;
  }

  void finish(int slot) {
    Slot& c = s[slot];
    if (c.pending) {
      for (int i = 0; i < parts; ++i) {
        DWORD got = 0;
        if (!GetOverlappedResult(c.h, &c.ov[i], &got, TRUE) || got != eb / parts)
          throw std::runtime_error("ExpertStore: read failed " + std::to_string(GetLastError()));
      }
      c.pending = false;
    }
    if (c.unflushed) {
      if (slots.flush) slots.flush(slot);
      c.unflushed = false;
    }
  }
};

ExpertStore::ExpertStore(const std::string& experts_bin, int layers, int experts_per_layer, size_t expert_bytes,
                         Slots slots, int fallback_slots)
    : p_(new Impl) {
  auto& p = *p_;
  p.layers = layers, p.epl = experts_per_layer, p.eb = expert_bytes;
  if (expert_bytes % 4096) throw std::runtime_error("ExpertStore: expert_bytes must be a multiple of 4096");
  if (slots.count == 0) {
    p.own = static_cast<uint8_t*>(
        VirtualAlloc(nullptr, size_t(fallback_slots) * expert_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!p.own) throw std::runtime_error("ExpertStore: cannot allocate slots");
    uint8_t* base = p.own;
    slots.count = fallback_slots;
    slots.ptr = [base, expert_bytes](int s) { return base + size_t(s) * expert_bytes; };
  }
  p.slots = std::move(slots);
  for (HANDLE* h : {&p.file, &p.file_low}) {
    *h = CreateFileA(experts_bin.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                     FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (*h == INVALID_HANDLE_VALUE) throw std::runtime_error("ExpertStore: cannot open " + experts_bin);
  }
  FILE_IO_PRIORITY_HINT_INFO hint{IoPriorityHintLow};
  low_priority_ok = SetFileInformationByHandle(p.file_low, FileIoPriorityHintInfo, &hint, sizeof hint) != 0;
  p.slot_of.assign(size_t(layers) * experts_per_layer, -1);
  p.sticky.assign(size_t(layers) * experts_per_layer, 0);
  p.s.resize(p.slots.count);
  for (auto& c : p.s)
    for (auto& o : c.ov) o.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
  p.io = std::thread([&p] { p.io_loop(); });
}

ExpertStore::~ExpertStore() {
  auto& p = *p_;
  if (p.io.joinable()) {
    {
      std::lock_guard<std::mutex> lk(p.mu);
      p.stop = true;
    }
    p.cv.notify_one();
    p.io.join();  // drains the queue first
  }
  for (int i = 0; i < int(p.s.size()); ++i)
    if (p.s[i].pending)
      for (int k = 0; k < p.parts; ++k) {
        DWORD got;
        GetOverlappedResult(p.s[i].h, &p.s[i].ov[k], &got, TRUE);
      }
  for (auto& c : p.s)
    for (auto& o : c.ov) CloseHandle(o.hEvent);
  CloseHandle(p.file);
  CloseHandle(p.file_low);
  if (p.own) VirtualFree(p.own, 0, MEM_RELEASE);
}

int ExpertStore::slots() const { return p_->slots.count; }

int ExpertStore::sticky_count() const { return p_->n_sticky; }

void ExpertStore::set_sticky(const int* keys, int n) {
  auto& p = *p_;
  std::fill(p.sticky.begin(), p.sticky.end(), 0);
  p.n_sticky = 0;
  for (int i = 0; i < n; ++i)
    if (keys[i] >= 0 && keys[i] < int(p.sticky.size()) && !p.sticky[keys[i]]) p.sticky[keys[i]] = 1, ++p.n_sticky;
  if (p.n_sticky > p.slots.count - 512) throw std::runtime_error("ExpertStore: too many sticky experts for the slots");
}

void ExpertStore::preload_sticky() {
  auto& p = *p_;
  std::vector<int> ids;
  for (int l = 0; l < p.layers; ++l) {
    ids.clear();
    for (int e = 0; e < p.epl; ++e)
      if (p.sticky[size_t(l) * p.epl + e] && p.slot_of[size_t(l) * p.epl + e] < 0) ids.push_back(e);
    prefetch(l, ids.data(), int(ids.size()));
    for (int e : ids) p.finish(p.slot_of[size_t(l) * p.epl + e]), p.s[p.slot_of[size_t(l) * p.epl + e]].prefetched = false;
  }
  stats = {};
}

void ExpertStore::set_max_freq(int f) { p_->max_freq = std::max(1, f); }

void ExpertStore::set_low_priority_prefetch(bool on) { p_->low_prefetch = on; }

void ExpertStore::set_read_parts(int n) {
  if (n < 1 || n > kMaxParts || p_->eb % (size_t(n) * 4096)) throw std::runtime_error("ExpertStore: bad read parts");
  p_->parts = n;
}

void ExpertStore::acquire(int layer, const int* ids, int n, int* slots, const uint8_t** ptrs) {
  int local[512];
  std::vector<int> big;
  int* sl = slots ? slots : (n <= 512 ? local : (big.resize(n), big.data()));
  acquire_nowait(layer, ids, n, sl, nullptr, nullptr);
  const auto t0 = clk::now();
  for (int i = 0; i < n; ++i) p_->finish(sl[i]);
  stats.wait_us += std::chrono::duration<double, std::micro>(clk::now() - t0).count();
  if (ptrs)
    for (int i = 0; i < n; ++i) ptrs[i] = p_->slots.ptr(sl[i]);
}

void ExpertStore::wait_slot(int s) {
  const auto t0 = clk::now();
  p_->finish(s);
  stats.wait_us += std::chrono::duration<double, std::micro>(clk::now() - t0).count();
}

void ExpertStore::acquire_nowait(int layer, const int* ids, int n, int* sl, const uint8_t** ptrs, bool* ready) {
  auto& p = *p_;
  ++p.epoch;
  p.cur_layer = layer;
  for (int e = 0; e < p.epl; ++e)  // this layer runs now: what was read ahead for it and is not used is a wrong guess
    if (const int s = p.slot_of[size_t(layer) * p.epl + e]; s >= 0) p.s[s].keep = false;
  // pin the resident ones first so that the misses cannot evict them
  for (int i = 0; i < n; ++i) {
    const int key = layer * p.epl + ids[i];
    const int s = p.slot_of[key];
    sl[i] = s;
    if (s >= 0) {
      auto& c = p.s[s];
      c.pin = p.epoch, c.freq = std::min(c.freq + 1, p.max_freq);
      ++stats.hits;
      if (c.prefetched) {
        ++stats.pf_hits;
        if (c.pending && !c.done()) ++stats.pf_late;
        c.prefetched = false, c.keep = false;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    if (sl[i] >= 0) continue;
    const int key = layer * p.epl + ids[i];
    if (const int s = p.slot_of[key]; s >= 0) {  // duplicate id in the batch
      sl[i] = s;
      continue;
    }
    const int s = p.evict_target();
    p.issue(s, key, stats);
    p.s[s].pin = p.epoch;
    sl[i] = s;
    ++stats.misses;
  }
  for (int i = 0; i < n; ++i) {
    auto& c = p.s[sl[i]];
    if (c.pending && c.done()) p.finish(sl[i]);  // a finished prefetch: complete it now
    if (ready) ready[i] = !c.pending;
    if (ptrs) ptrs[i] = p.slots.ptr(sl[i]);
  }
}

void ExpertStore::prefetch(int layer, const int* ids, int n, bool keep) {
  auto& p = *p_;
  for (int i = 0; i < n; ++i) {
    const int key = layer * p.epl + ids[i];
    if (const int r = p.slot_of[key]; r >= 0) {  // resident: keep it until its layer runs
      if (keep) p.s[r].keep = true;
      continue;
    }
    const int s = p.evict_target();
    p.issue(s, key, stats, true);
    p.s[s].prefetched = true, p.s[s].keep = keep;
    p.s[s].freq = 0;  // a wrong guess goes first
    ++stats.prefetched;
  }
}

const uint8_t* ExpertStore::expert(int layer, int e) {
  const uint8_t* ptr;
  acquire(layer, &e, 1, nullptr, &ptr);
  return ptr;
}

}  // namespace xe
