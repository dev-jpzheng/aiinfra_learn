#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

__global__ void kernel_v0(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];
   unsigned int tid = threadIdx.x;
   unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

   smem[tid] = (i < N) ? input[i] : 0.f;
   __syncthreads();

   for (unsigned int s = 1; s < blockDim.x; s *= 2) {
      if (0 == tid % (s * 2))
         smem[tid] += smem[tid + s];
      __syncthreads();
   }

   if (0 == tid)
      output[blockIdx.x] = smem[tid];
}

__global__ void kernel_v1(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];
   unsigned tid = threadIdx.x;
   unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
   smem[tid] = (gid < N) ? input[gid] : 0.f;
   __syncthreads();
   for (int s = 1; s < blockDim.x; s *= 2) {
      int idx = tid * 2 * s;
      if (idx < blockDim.x)
         smem[idx] += smem[idx + s];
      __syncthreads();
   }
   if (0 == tid)
      output[blockIdx.x] = smem[tid];
}

__global__ void kernel_v2(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];
   int tid = threadIdx.x;
   int gid = blockIdx.x * blockDim.x + threadIdx.x;
   smem[tid] = (gid < N) ? input[gid] : 0.f;
   __syncthreads();
   for (int s = blockDim.x / 2; s >= 1; s >>= 1) {
      if (tid < s)
         smem[tid] += smem[tid + s];
      __syncthreads();
   }
   if (0 == tid)
      output[blockIdx.x] = smem[tid];
}

__global__ void kernel_v3(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];
   int tid = threadIdx.x;
   int gid = blockIdx.x * blockDim.x * 2 + threadIdx.x;
   float val = 0.f;
   if (gid < N)
      val += input[gid];
   if (gid + blockDim.x < N)
      val += input[gid + blockDim.x];
   smem[tid] = val;
   __syncthreads();
   for (int s = blockDim.x / 2; s >= 1; s >>= 1) {
      if (tid < s)
         smem[tid] += smem[tid + s];
      __syncthreads();
   }
   if (0 == tid)
      output[blockIdx.x] = smem[tid];
}

__device__ void v4_warp_reduce(volatile float* smem, int tid) {
   smem[tid] += smem[tid + 32];
   __syncwarp();
   smem[tid] += smem[tid + 16];
   __syncwarp();
   smem[tid] += smem[tid + 8];
   __syncwarp();
   smem[tid] += smem[tid + 4];
   __syncwarp();
   smem[tid] += smem[tid + 2];
   __syncwarp();
   smem[tid] += smem[tid + 1];
   __syncwarp();
}

__global__ void kernel_v4(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];
   int tid = threadIdx.x;
   int gid = blockIdx.x * blockDim.x * 2 + threadIdx.x;
   float val = 0.f;
   if (gid < N)
      val += input[gid];
   if (gid + blockDim.x < N)
      val += input[gid + blockDim.x];
   smem[tid] = val;
   __syncthreads();

   for (int s = blockDim.x / 2; s > 32; s >>= 1) {
      if (tid < s)
         smem[tid] += smem[tid + s];
      __syncthreads();
   }
   if (tid < 32)
      v4_warp_reduce(smem, tid);
   if (0 == tid)
      output[blockIdx.x] = smem[tid];
}

template<int BLOCK_SIZE>
__global__ void kernel_v5(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];

   int tid = threadIdx.x;
   int gid = blockIdx.x * blockDim.x * 2 + threadIdx.x;

   float val = 0.f;
   if (gid < N)
      val += input[gid];
   if (gid + blockDim.x < N)
      val += input[gid + blockDim.x];
   smem[tid] = val;
   __syncthreads();

   auto fnReduce = [](float* smem, int tid, int half_size) {
      if (tid < half_size)
         smem[tid] += smem[tid + half_size];
      __syncthreads();
   };

   if (BLOCK_SIZE >= 512)
      fnReduce(smem, tid, 256);
   if (BLOCK_SIZE >= 256)
      fnReduce(smem, tid, 128);
   if (BLOCK_SIZE >= 128)
      fnReduce(smem, tid, 64);

   auto fnWarpReduce = [](volatile float* smem, int tid, int half_size) {
      smem[tid] += smem[tid + half_size];
      __syncwarp();
   };

   if (tid < 32) {
      if (BLOCK_SIZE >= 64)
         fnWarpReduce(smem, tid, 32);
      fnWarpReduce(smem, tid, 16);
      fnWarpReduce(smem, tid, 8);
      fnWarpReduce(smem, tid, 4);
      fnWarpReduce(smem, tid, 2);
      fnWarpReduce(smem, tid, 1);
   }

   if (0 == tid)
      output[blockIdx.x] = smem[tid];
}

__global__ void kernel_v6(const float* __restrict__ input, float* __restrict__ output, int N) {
   int tid = threadIdx.x;
   int lane_id = tid % 32;
   int warp_id = tid / 32;
   int gid = blockIdx.x * blockDim.x * 2 + threadIdx.x;
   float val = 0.f;
   if (gid < N)
      val += input[gid];
   if (gid + blockDim.x < N)
      val += input[gid + blockDim.x];

   auto fnWarpReduce = [&val]() {
      for (int delta = 16; delta >= 1; delta >>= 1)
         val += __shfl_down_sync(0xffffffff, val, delta);
   };

   fnWarpReduce();

   __shared__ float warp_smem[32];
   if (0 == lane_id)
      warp_smem[warp_id] = val;
   __syncthreads();

   int num_warps = blockDim.x / 32;
   if (0 == warp_id) {
      val = (lane_id < num_warps) ? warp_smem[lane_id] : 0.f;
      fnWarpReduce();
   }

   if (0 == tid)
      output[blockIdx.x] = val;
}

__global__ void kernel_v7(const float* __restrict__ input, float* __restrict__ output, int N) {
   int tid = threadIdx.x;
   int lane_id = tid % 32;
   int warp_id = tid / 32;

   float4* input4 = reinterpret_cast<float4*>(input);
   int N4 = N / 4;

   float val = 0.f;
   for (int idx = blockIdx.x * blockDim.x + tid; idx < N4; idx += gridDim.x * blockDim.x) {
      float4 data = input4[idx];
      val += data.x + data.y + data.z + data.w;
   }

   for (int idx = N4 * 4 + blockIdx.x * blockDim.x + tid; idx < N; idx += gridDim.x * blockDim.x)
      val += input[idx];

   auto fnWarpReduce = [&val]() {
      for (int offset = 16; offset >= 1; offset >>= 1)
         val += __shfl_down_sync(0xffffffff, val, offset);
   };

   fnWarpReduce();

   __shared__ float warp_smem[32];
   if (0 == lane_id)
      warp_smem[warp_id] = val;
   __syncthreads();

   int num_warps = blockDim.x / 32;
   if (0 == warp_id) {
      val = (lane_id < num_warps) ? warp_smem[lane_id] : 0.f;
      fnWarpReduce();
   }

   if (0 == tid)
      output[blockIdx.x] = val;
}

typedef int (*Launcher)(const float*, float*, int, int);

static int run_v0(const float* in, float* out, int N, int block) {
   int grid = (N + block - 1) / block;
   kernel_v0<<<grid, block, block * sizeof(float)>>>(in, out, N);
   return grid;
}

static int run_v1(const float* in, float* out, int N, int block) {
   int grid = (N + block - 1) / block;
   kernel_v1<<<grid, block, block * sizeof(float)>>>(in, out, N);
   return grid;
}

static int run_v2(const float* in, float* out, int N, int block) {
   int grid = (N + block - 1) / block;
   kernel_v2<<<grid, block, block * sizeof(float)>>>(in, out, N);
   return grid;
}

static int run_v3(const float* in, float* out, int N, int block) {
   int grid = (N + 2 * block - 1) / (2 * block);
   kernel_v3<<<grid, block, block * sizeof(float)>>>(in, out, N);
   return grid;
}

static int run_v4(const float* in, float* out, int N, int block) {
   int grid = (N + 2 * block - 1) / (2 * block);
   kernel_v4<<<grid, block, block * sizeof(float)>>>(in, out, N);
   return grid;
}

static int run_v5(const float* in, float* out, int N, int) {
   int grid = (N + 511) / 512;
   kernel_v5<256><<<grid, 256, 256 * sizeof(float)>>>(in, out, N);
   return grid;
}

static int run_v6(const float* in, float* out, int N, int block) {
   int grid = (N + 2 * block - 1) / (2 * block);
   kernel_v6<<<grid, block>>>(in, out, N);
   return grid;
}

static int run_v7(const float* in, float* out, int N, int block) {
   static int sm_count = [] {
      int n = 0;
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0);
      return n;
   }();
   int grid = (N + block * 4 - 1) / (block * 4);
   if (grid > sm_count * 4)
      grid = sm_count * 4;
   if (grid < 1)
      grid = 1;
   kernel_v7<<<grid, block>>>(in, out, N);
   return grid;
}

int main(int argc, char** argv) {
   const int block = 256;
   const int maxN = (1 << 24) + 123;
   const int perfN = 1 << 24;
   const int max_partials = (maxN + block - 1) / block;

   std::vector<float> h_input(maxN);
   srand(42);
   for (int i = 0; i < maxN; ++i)
      h_input[i] = 2.f * rand() / RAND_MAX - 1.f;

   float* d_input = nullptr;
   float* d_output = nullptr;
   cudaMalloc(&d_input, maxN * sizeof(float));
   cudaMalloc(&d_output, max_partials * sizeof(float));
   cudaMemcpy(d_input, h_input.data(), maxN * sizeof(float), cudaMemcpyHostToDevice);

   std::vector<float> h_partial(max_partials);
   const int sizes[] = {1, 31, 255, 257, 1 << 20, maxN};
   const int num_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

   auto test = [&](const char* name, Launcher fn) {
      int passed = 0;
      for (int N : sizes) {
         int count = fn(d_input, d_output, N, block);
         cudaError_t err = cudaDeviceSynchronize();
         if (err != cudaSuccess) {
            printf("[%s] N=%d CUDA error: %s\n", name, N, cudaGetErrorString(err));
            return;
         }
         cudaMemcpy(h_partial.data(), d_output, count * sizeof(float), cudaMemcpyDeviceToHost);
         double ref = 0.0, got = 0.0;
         for (int i = 0; i < N; ++i)
            ref += h_input[i];
         for (int i = 0; i < count; ++i)
            got += h_partial[i];
         double tol = 1e-4 + 1e-5 * N;
         if (fabs(got - ref) <= tol)
            ++passed;
         else
            printf("[%s] N=%d FAIL got=%.6f ref=%.6f\n", name, N, got, ref);
      }
      printf("[%s] correctness %d/%d\n", name, passed, num_sizes);

      for (int i = 0; i < 3; ++i)
         fn(d_input, d_output, perfN, block);
      cudaDeviceSynchronize();

      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      const int iters = 20;
      cudaEventRecord(start);
      for (int i = 0; i < iters; ++i)
         fn(d_input, d_output, perfN, block);
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);
      float ms = 0.f;
      cudaEventElapsedTime(&ms, start, stop);
      ms /= iters;
      double gbps = (double)perfN * sizeof(float) / (ms * 1e6);
      printf("[%s] perf N=%d  %.3f ms  %.1f GB/s\n", name, perfN, ms, gbps);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
   };

   struct TestCase { const char* name; Launcher fn; };
   const TestCase cases[] = {
      {"v0", run_v0}, {"v1", run_v1}, {"v2", run_v2}, {"v3", run_v3},
      {"v4", run_v4}, {"v5", run_v5}, {"v6", run_v6}, {"v7", run_v7},
   };
   const int num_cases = (int)(sizeof(cases) / sizeof(cases[0]));

   for (int a = 1; a < argc; ++a) {
      bool found = false;
      for (int c = 0; c < num_cases; ++c)
         if (strcmp(argv[a], cases[c].name) == 0 || strcmp(argv[a], cases[c].name + 1) == 0)
            found = true;
      if (!found) {
         printf("unknown version: %s (usage: %s [v0..v7 ...])\n", argv[a], argv[0]);
         return 1;
      }
   }

   for (int c = 0; c < num_cases; ++c) {
      bool selected = argc == 1;
      for (int a = 1; a < argc && !selected; ++a)
         selected = strcmp(argv[a], cases[c].name) == 0 || strcmp(argv[a], cases[c].name + 1) == 0;
      if (selected)
         test(cases[c].name, cases[c].fn);
   }

   cudaFree(d_input);
   cudaFree(d_output);
   return 0;
}
