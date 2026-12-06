cmake_minimum_required(VERSION 3.18)
project(ops_learn LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE)
   set(CMAKE_BUILD_TYPE Release)
endif()

# V100=70 A100=80 RTX30xx=86 RTX40xx=89 H100=90
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
   set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

option(BUILD_REDUCTION "Build reduction kernels" ON)
option(BUILD_GEMM "Build gemm kernels" OFF)
option(BUILD_SOFTMAX "Build softmax kernels" OFF)
option(BUILD_ATTENTION "Build attention kernels" OFF)

if(BUILD_REDUCTION)
   add_executable(reduction ops/reduction.cu)
endif()

if(BUILD_GEMM)
   add_executable(gemm ops/gemm.cu)
endif()

if(BUILD_SOFTMAX)
   add_executable(softmax ops/softmax.cu)
endif()

if(BUILD_ATTENTION)
   add_executable(attention ops/attention.cu)
endif()
