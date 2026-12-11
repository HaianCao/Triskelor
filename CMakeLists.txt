cmake_minimum_required(VERSION 3.30)
project(triskelor VERSION 1.0.0 LANGUAGES CXX)

# Release only: the XRT DLL shipped with the NPU driver needs the release C++ runtime (a Debug
# build breaks the std::string ABI).
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT MSVC)
  message(FATAL_ERROR "Triskelor builds with MSVC on Windows only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# LLVM's OpenMP (libomp140): idle workers stop spinning after KMP_BLOCKTIME, which leaves the
# chip's power budget to the iGPU and the busy cores (2k-token prefill: 10.7 s -> 8.0 s).
option(XE_OPENMP_LLVM "Use the LLVM OpenMP runtime" ON)
if(XE_OPENMP_LLVM)
  add_compile_options(/openmp:llvm)
else()
  add_compile_options(/openmp)
endif()
add_compile_options(/Zc:__cplusplus /EHsc /W3 /O2 /arch:AVX512)
add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)

# ---------------------------------------------------------------- iGPU (Direct3D 12 compute)
# Shaders are compiled to Shader Model 6 bytecode headers at build time (dxc, Windows SDK).
file(GLOB WINSDK_DXC_DIRS LIST_DIRECTORIES true
  "C:/Program Files (x86)/Windows Kits/10/bin/10.*/x64")
if(WINSDK_DXC_DIRS)
  list(SORT WINSDK_DXC_DIRS ORDER DESCENDING)
endif()
find_program(DXC dxc REQUIRED PATHS ${WINSDK_DXC_DIRS})
set(GEN ${CMAKE_CURRENT_BINARY_DIR}/gen)
file(MAKE_DIRECTORY ${GEN})

# xe_shader(<source> <entry> <symbol> <header> [defines...])
function(xe_shader source entry symbol header)
  add_custom_command(OUTPUT ${GEN}/${header}
    COMMAND ${DXC} -nologo -T cs_6_0 -E ${entry} -O3 ${ARGN} -Vn ${symbol} -Fh ${GEN}/${header}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/${source}
    DEPENDS src/gpu/${source}
    VERBATIM)
  target_sources(triskelor_gpu PRIVATE ${GEN}/${header})
endfunction()

add_library(triskelor_gpu STATIC
  src/gpu/igpu_gemv.cpp
  src/gpu/igpu_gdn.cpp
  src/gpu/igpu_qsa.cpp)
xe_shader(gdn_recur.hlsl gdn kGdnRecurCs gdn_recur_cs.h)
xe_shader(gdn_recur.hlsl gdn_ab kGdnAbCs gdn_ab_cs.h)
xe_shader(qsa_attn.hlsl qsa kQsaAttnCs qsa_attn_cs.h)
xe_shader(qsa_attn.hlsl qsa kQsaAttn8Cs qsa_attn8_cs.h -D KV8)
xe_shader(qsa_index.hlsl qsa_index kQsaIndexCs qsa_index_cs.h)
target_include_directories(triskelor_gpu PUBLIC src PRIVATE ${GEN})
target_link_libraries(triskelor_gpu PUBLIC d3d12 dxgi d3dcompiler)

# ---------------------------------------------------------------- CPU kernels and layers
add_library(triskelor_cpu STATIC
  src/kernels_cpu/q4nx_gemv.cpp
  src/model/gdn.cpp
  src/model/qsa.cpp
  src/model/moe.cpp
  src/model/expert_store.cpp)
target_include_directories(triskelor_cpu PUBLIC src)
target_link_libraries(triskelor_cpu PUBLIC triskelor_gpu)

# ---------------------------------------------------------------- whole model
add_library(triskelor_model STATIC
  src/host/myllm.cpp
  src/host/tokenizer.cpp
  src/host/api_json.cpp
  src/host/chat_template.cpp
  src/model/qwen4.cpp
  src/model/vision.cpp)
target_link_libraries(triskelor_model PUBLIC
  triskelor_cpu windowscodecs ole32 mfplat mfreadwrite mfuuid)

# ---------------------------------------------------------------- the program
add_executable(triskelor
  src/app/main.cpp
  src/app/options.cpp
  src/app/runtime.cpp
  src/app/eval.cpp
  src/app/chat.cpp
  src/app/generate.cpp
  src/app/server.cpp
  src/app/api_compat.cpp)
target_link_libraries(triskelor PRIVATE triskelor_model ws2_32)
target_compile_definitions(triskelor PRIVATE TRISKELOR_VERSION="${PROJECT_VERSION}")

if(XE_OPENMP_LLVM)  # the OpenMP runtime next to the executable
  set(_libomp_globs "")
  if(DEFINED ENV{VCToolsRedistDir})
    list(APPEND _libomp_globs
      "$ENV{VCToolsRedistDir}/x64/Microsoft.VC*.OpenMP.LLVM"
      "$ENV{VCToolsRedistDir}/debug_nonredist/x64/Microsoft.VC*.OpenMP.LLVM")
  endif()
  get_filename_component(_cxx_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
  get_filename_component(_msvc_ver_dir "${_cxx_bin_dir}/../../.." ABSOLUTE)
  get_filename_component(_msvc_tools_dir "${_msvc_ver_dir}/../.." ABSOLUTE)
  list(APPEND _libomp_globs
    "${_msvc_tools_dir}/Redist/MSVC/*/x64/Microsoft.VC*.OpenMP.LLVM"
    "${_msvc_tools_dir}/Redist/MSVC/*/debug_nonredist/x64/Microsoft.VC*.OpenMP.LLVM")
  file(GLOB LIBOMP_DIRS LIST_DIRECTORIES true ${_libomp_globs})
  if(LIBOMP_DIRS)
    list(SORT LIBOMP_DIRS ORDER DESCENDING)
  endif()
  find_file(LIBOMP_DLL libomp140.x86_64.dll PATHS ${LIBOMP_DIRS} NO_DEFAULT_PATH)
  if(NOT LIBOMP_DLL)
    message(FATAL_ERROR
      "libomp140.x86_64.dll not found. Install the Visual Studio C++ LLVM/OpenMP component, or pass -DXE_OPENMP_LLVM=OFF.")
  endif()
  add_custom_command(TARGET triskelor POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${LIBOMP_DLL} $<TARGET_FILE_DIR:triskelor>)
endif()

# ---------------------------------------------------------------- NPU (optional, needs XRT)
option(XE_REQUIRE_NPU "Require XRT SDK and fail if NPU support cannot be built" OFF)
set(_xrt_local "${CMAKE_CURRENT_SOURCE_DIR}/third_party/XRT")
if(DEFINED ENV{XRT_ROOT} AND EXISTS "$ENV{XRT_ROOT}/share/cmake/XRT")
  set(_xrt_default "$ENV{XRT_ROOT}")
elseif(EXISTS "C:/Xilinx/XRT/share/cmake/XRT")
  set(_xrt_default "C:/Xilinx/XRT")
elseif(EXISTS "${_xrt_local}/share/cmake/XRT")
  set(_xrt_default "${_xrt_local}")
else()
  set(_xrt_default "C:/Xilinx/XRT")
endif()
set(XRT_ROOT "${_xrt_default}" CACHE PATH "XRT SDK root")
if(NOT EXISTS "${XRT_ROOT}/share/cmake/XRT" AND EXISTS "${_xrt_local}/share/cmake/XRT")
  set(XRT_ROOT "${_xrt_local}" CACHE PATH "XRT SDK root" FORCE)
endif()
find_package(XRT QUIET PATHS "${XRT_ROOT}/share/cmake/XRT" NO_DEFAULT_PATH)
if(XRT_FOUND)
  add_library(triskelor_npu STATIC
    src/npu/npu_ffn.cpp
    src/npu/npu_experts.cpp
    src/npu/npu_gemm.cpp)
  target_include_directories(triskelor_npu PUBLIC src)
  target_include_directories(triskelor_npu SYSTEM PUBLIC "${XRT_ROOT}/include")
  target_link_directories(triskelor_npu PUBLIC "${XRT_ROOT}/lib")
  target_link_libraries(triskelor_npu PUBLIC triskelor_cpu xrt_coreutil)
  target_link_libraries(triskelor PRIVATE triskelor_npu)
  target_compile_definitions(triskelor PRIVATE XE_HAVE_NPU)
elseif(XE_REQUIRE_NPU)
  message(FATAL_ERROR "XRT SDK not found in ${XRT_ROOT}. Run .\\scripts\\setup.ps1 to download it into third_party\\XRT.")
else()
  message(STATUS "XRT not found in ${XRT_ROOT}: the NPU path is disabled (run scripts/setup.ps1 to install XRT SDK)")
endif()

# ---------------------------------------------------------------- tools and tests
add_executable(requant_experts tools/requant_experts.cpp)
target_link_libraries(requant_experts PRIVATE triskelor_model)

option(TRISKELOR_TESTS "Build the unit tests" ON)
if(TRISKELOR_TESTS)
  foreach(name test_gdn test_qsa test_moe test_gemm)
    add_executable(${name} tests/unit/${name}.cpp)
    target_link_libraries(${name} PRIVATE triskelor_cpu)
  endforeach()
  foreach(name tok_test template_test vision_test)
    add_executable(${name} tests/unit/${name}.cpp)
    target_link_libraries(${name} PRIVATE triskelor_model)
  endforeach()
endif()
