// igpu_gemv.cpp - see igpu_gemv.h. Kernel as tests/bench/bench_igpu_gemv.cpp (checked there against
// a scalar reference, rel err ~1e-7).
#include "igpu_gemv.h"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

using Microsoft::WRL::ComPtr;

namespace xe {

namespace {

void check(HRESULT hr, const char* what) {
  if (FAILED(hr)) {
    char b[160];
    std::snprintf(b, sizeof b, "IgpuGemv: %s failed 0x%08lx", what, (unsigned long)hr);
    throw std::runtime_error(b);
  }
}

// q4nx block (32 outputs x 256 inputs, 5120 B): bf16 scales [8 g][32 n], bf16 mins [8 g][32 n],
// codes at 1024 + (n / 16) * 2048 + k * 8 + (n % 16) / 2, low nibble for even n.
// 256 threads per 32 outputs: thread = (col: 8 outputs, k-group g, slot: every 8th block).
// NV vectors at once (x [NV][k], y [NV][ystride]): each weight is read once for all of them.
const char* kShader = R"(
ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);
cbuffer C : register(b0) { uint kb_n; uint ystride; uint xstride; uint pad2; };
groupshared float red[8][256];

float bf_lo(uint u) { return asfloat(u << 16); }
float bf_hi(uint u) { return asfloat(u & 0xffff0000u); }

[numthreads(256, 1, 1)]
void gemv(uint3 gid : SV_GroupID, uint t : SV_GroupIndex) {
  const uint c = t & 3, g = (t >> 2) & 7, slot = t >> 5;
  const uint hf = c >> 1, w = c & 1;
  float acc[NV][8];
  [unroll] for (uint v0 = 0; v0 < NV; ++v0) [unroll] for (uint o0 = 0; o0 < 8; ++o0) acc[v0][o0] = 0;
  for (uint kb = slot; kb < kb_n; kb += 8) {
    const uint base = (gid.x * kb_n + kb) * 5120;
    const uint4 sc = W.Load4(base + (g * 32 + hf * 16 + w * 8) * 2);
    const uint4 mn = W.Load4(base + 512 + (g * 32 + hf * 16 + w * 8) * 2);
    float a[NV][8];
    float sx[NV];
    [unroll] for (uint v1 = 0; v1 < NV; ++v1) {
      sx[v1] = 0;
      [unroll] for (uint o1 = 0; o1 < 8; ++o1) a[v1][o1] = 0;
    }
    const uint cb = base + 1024 + hf * 2048 + (g * 32) * 8 + w * 4;
    const uint xb = (kb * 256 + g * 32) * 4;
    [unroll] for (uint j = 0; j < 32; j += 4) {
      const uint u0 = W.Load(cb + (j + 0) * 8), u1 = W.Load(cb + (j + 1) * 8);
      const uint u2 = W.Load(cb + (j + 2) * 8), u3 = W.Load(cb + (j + 3) * 8);
      [unroll] for (uint v = 0; v < NV; ++v) {
        const float4 xv = asfloat(X.Load4(v * xstride + xb + j * 4));
        sx[v] += xv.x + xv.y + xv.z + xv.w;
        [unroll] for (uint o = 0; o < 8; ++o) {
          a[v][o] += float((u0 >> (4 * o)) & 15) * xv.x + float((u1 >> (4 * o)) & 15) * xv.y +
                     float((u2 >> (4 * o)) & 15) * xv.z + float((u3 >> (4 * o)) & 15) * xv.w;
        }
      }
    }
    const uint s4[4] = {sc.x, sc.y, sc.z, sc.w};
    const uint m4[4] = {mn.x, mn.y, mn.z, mn.w};
    [unroll] for (uint o = 0; o < 8; ++o) {
      const float s = (o & 1) ? bf_hi(s4[o >> 1]) : bf_lo(s4[o >> 1]);
      const float m = (o & 1) ? bf_hi(m4[o >> 1]) : bf_lo(m4[o >> 1]);
      [unroll] for (uint v = 0; v < NV; ++v) acc[v][o] += s * a[v][o] + m * sx[v];
    }
  }
  [unroll] for (uint v = 0; v < NV; ++v) {
    [unroll] for (uint o = 0; o < 8; ++o) red[o][t] = acc[v][o];
    GroupMemoryBarrierWithGroupSync();
    if (t < 32) {
      const uint cc = t >> 3, o = t & 7;
      float s = 0;
      for (uint i = 0; i < 64; ++i) s += red[o][cc + 4 * i];
      Y.Store((v * ystride + gid.x * 32 + t) * 4, asuint(s));
    }
    GroupMemoryBarrierWithGroupSync();
  }
}
)";

}  // namespace

struct IgpuGemv::Impl {
  int n = 0, k = 0, rows = 0, nv = 1;
  char name[128] = {};
  ComPtr<ID3D12Device> dev;
  ComPtr<ID3D12CommandQueue> q;
  ComPtr<ID3D12CommandAllocator> alloc;
  ComPtr<ID3D12GraphicsCommandList> list;
  ComPtr<ID3D12Fence> fence;
  HANDLE ev = nullptr;
  UINT64 fv = 0, freq = 0;
  ComPtr<ID3D12RootSignature> root;
  ComPtr<ID3D12PipelineState> pso[IgpuGemv::kMaxVectors];
  ComPtr<ID3D12QueryHeap> qh;
  ComPtr<ID3D12Resource> W, X, Y, qbuf;
  uint8_t* wp = nullptr;
  float* xp = nullptr;
  float* yp = nullptr;
  UINT64* tsp = nullptr;

  ComPtr<ID3D12Resource> buffer(size_t bytes, bool uav) {
    const D3D12_HEAP_PROPERTIES cu = {D3D12_HEAP_TYPE_CUSTOM, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0};
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes, rd.Height = 1, rd.DepthOrArraySize = 1, rd.MipLevels = 1, rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ComPtr<ID3D12Resource> r;
    check(dev->CreateCommittedResource(&cu, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)),
          "CreateCommittedResource");
    return r;
  }
};

IgpuGemv::IgpuGemv(const uint8_t* w, int n, int k) : p_(new Impl) {
  auto& p = *p_;
  if (n % 32 || k % 256) throw std::runtime_error("IgpuGemv: n % 32, k % 256");
  p.n = n, p.k = k;
  ComPtr<IDXGIFactory6> fac;
  check(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)), "CreateDXGIFactory2");
  ComPtr<IDXGIAdapter1> ad;
  for (UINT i = 0; fac->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) != DXGI_ERROR_NOT_FOUND; ++i) {
    DXGI_ADAPTER_DESC1 d;
    ad->GetDesc1(&d);
    if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      std::snprintf(p.name, sizeof p.name, "%ls", d.Description);
      break;
    }
    ad.Reset();
  }
  if (!ad) throw std::runtime_error("IgpuGemv: no hardware adapter");
  check(D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&p.dev)), "D3D12CreateDevice");
  D3D12_FEATURE_DATA_ARCHITECTURE arch = {};
  check(p.dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof arch), "CheckFeatureSupport");
  if (!arch.UMA) throw std::runtime_error("IgpuGemv: not a UMA (integrated) GPU");
  D3D12_COMMAND_QUEUE_DESC qd = {};
  qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  check(p.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&p.q)), "CreateCommandQueue");
  check(p.q->GetTimestampFrequency(&p.freq), "GetTimestampFrequency");
  check(p.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&p.alloc)), "CreateCommandAllocator");
  check(p.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, p.alloc.Get(), nullptr, IID_PPV_ARGS(&p.list)),
        "CreateCommandList");
  check(p.list->Close(), "Close");
  check(p.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&p.fence)), "CreateFence");
  p.ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);

  D3D12_ROOT_PARAMETER rp[4] = {};
  rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  rp[0].Constants = {0, 0, 4};
  rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  rp[1].Descriptor = {0, 0};
  rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  rp[2].Descriptor = {1, 0};
  rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  rp[3].Descriptor = {0, 0};
  D3D12_ROOT_SIGNATURE_DESC rsd = {4, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  ComPtr<ID3DBlob> rsb, rse;
  check(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &rse), "D3D12SerializeRootSignature");
  check(p.dev->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&p.root)),
        "CreateRootSignature");
  for (int v = 1; v <= kMaxVectors; ++v) {  // one pipeline per vector count
    char nv[4];
    std::snprintf(nv, sizeof nv, "%d", v);
    const D3D_SHADER_MACRO defs[] = {{"NV", nv}, {nullptr, nullptr}};
    ComPtr<ID3DBlob> code, err;
    if (FAILED(D3DCompile(kShader, std::strlen(kShader), "igpu_gemv", defs, nullptr, "gemv", "cs_5_1",
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err)))
      throw std::runtime_error(std::string("IgpuGemv: shader: ") + (err ? (const char*)err->GetBufferPointer() : "?"));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = p.root.Get();
    pd.CS = {code->GetBufferPointer(), code->GetBufferSize()};
    check(p.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p.pso[v - 1])), "CreateComputePipelineState");
  }

  D3D12_QUERY_HEAP_DESC qhd = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
  check(p.dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&p.qh)), "CreateQueryHeap");
  {
    D3D12_HEAP_PROPERTIES rb = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = 256, rd.Height = 1, rd.DepthOrArraySize = 1, rd.MipLevels = 1, rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    check(p.dev->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                         IID_PPV_ARGS(&p.qbuf)),
          "readback");
    check(p.qbuf->Map(0, nullptr, reinterpret_cast<void**>(&p.tsp)), "Map");
  }
  const size_t wbytes = size_t(n) / 32 * (k / 256) * 5120;
  p.W = p.buffer(wbytes, false);
  p.X = p.buffer(size_t(kMaxVectors) * k * 4, false);
  p.Y = p.buffer(size_t(kMaxVectors) * n * 4, true);
  check(p.W->Map(0, nullptr, reinterpret_cast<void**>(&p.wp)), "Map W");  // stays mapped: the CPU reads it too
  std::memcpy(p.wp, w, wbytes);
  check(p.X->Map(0, nullptr, reinterpret_cast<void**>(&p.xp)), "Map X");
  check(p.Y->Map(0, nullptr, reinterpret_cast<void**>(&p.yp)), "Map Y");
}

IgpuGemv::~IgpuGemv() {
  if (p_ && p_->ev) CloseHandle(p_->ev);
}

const char* IgpuGemv::adapter() const { return p_->name; }
const uint8_t* IgpuGemv::weights() const { return p_->wp; }

void IgpuGemv::run(const float* x, float* y) {
  start(x, p_->n);
  finish(y);
}

void IgpuGemv::start(const float* x, int rows) { start(x, 1, rows); }

void IgpuGemv::start(const float* x, int nv, int rows) {
  auto& p = *p_;
  if (nv < 1 || nv > kMaxVectors) throw std::runtime_error("IgpuGemv: 1 to 4 vectors");
  p.rows = rows, p.nv = nv;
  if (rows <= 0) return;
  std::memcpy(p.xp, x, sizeof(float) * p.k * nv);
  check(p.alloc->Reset(), "alloc Reset");
  check(p.list->Reset(p.alloc.Get(), nullptr), "list Reset");
  const UINT c[4] = {UINT(p.k / 256), UINT(p.n), UINT(p.k * 4), 0};
  p.list->EndQuery(p.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
  p.list->SetComputeRootSignature(p.root.Get());
  p.list->SetPipelineState(p.pso[nv - 1].Get());
  p.list->SetComputeRoot32BitConstants(0, 4, c, 0);
  p.list->SetComputeRootShaderResourceView(1, p.W->GetGPUVirtualAddress());
  p.list->SetComputeRootShaderResourceView(2, p.X->GetGPUVirtualAddress());
  p.list->SetComputeRootUnorderedAccessView(3, p.Y->GetGPUVirtualAddress());
  p.list->Dispatch(UINT(rows / 32), 1, 1);
  p.list->EndQuery(p.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
  p.list->ResolveQueryData(p.qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, p.qbuf.Get(), 0);
  check(p.list->Close(), "Close");
  ID3D12CommandList* l[] = {p.list.Get()};
  p.q->ExecuteCommandLists(1, l);
  check(p.q->Signal(p.fence.Get(), ++p.fv), "Signal");
}

void IgpuGemv::finish(float* y) { finish(y, p_->n); }

void IgpuGemv::finish(float* y, int ldy) {
  auto& p = *p_;
  if (p.rows <= 0) return;
  if (p.fence->GetCompletedValue() < p.fv) {
    check(p.fence->SetEventOnCompletion(p.fv, p.ev), "SetEventOnCompletion");
    WaitForSingleObject(p.ev, INFINITE);
  }
  last_gpu_us = double(p.tsp[1] - p.tsp[0]) * 1e6 / double(p.freq);
  for (int v = 0; v < p.nv; ++v) std::memcpy(y + size_t(v) * ldy, p.yp + size_t(v) * p.n, sizeof(float) * p.rows);
  p.rows = 0;
}

}  // namespace xe
