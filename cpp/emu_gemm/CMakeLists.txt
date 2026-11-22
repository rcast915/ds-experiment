cmake_minimum_required(VERSION 3.20)
project(emu_gemm LANGUAGES CXX)

# libemu_dgemm_ffi.so: f64 GEMM through cuBLAS as an XLA FFI handler (symbol
# `EmuDgemm`), with cuBLAS FP64 emulation switched on per call (attribute
# emulate=1). Loaded and registered by the proxy plugin as target
# "emu_dgemm". Built by ds_setup.sh into cpp/emu_gemm/build. Needs a CUDA
# 13.0 Update 2+ toolkit (CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH). Host-only C++.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)

add_library(emu_dgemm_ffi SHARED emu_dgemm_ffi.cc)
target_include_directories(emu_dgemm_ffi PRIVATE /opt/xla-ffi)
target_link_libraries(emu_dgemm_ffi PRIVATE CUDA::cublas CUDA::cudart)
