#include <stdio.h>
#include <stdlib.h>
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
   if (gid < N)
      smem[tid] = input[gid];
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
   if (gid < N)
      smem[tid] = input[gid];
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

__device__ void v4_warp_reduce(float* smem, int tid) {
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

   auto fnReduce = [&smem, &tid](int half_size) {
      if (tid < half_size)
         smem[tid] += smem[tid + half_size];
      __syncthreads();
   };

   if (BLOCK_SIZE >= 512)
      fnReduce(256);
   if (BLOCK_SIZE >= 256)
      fnReduce(128);
   if (BLOCK_SIZE >= 128)
      fnReduce(64);

   auto fnWarpReduce = [&smem, &tid](int half_size) {
      smem[tid] += smem[tid + half_size];
      __syncwarp();
   };

   if (tid < 32) {
      if (BLOCK_SIZE >= 64)
         fnWarpReduce(32);
      fnWarpReduce(16);
      fnWarpReduce(8);
      fnWarpReduce(4);
      fnWarpReduce(2);
      fnWarpReduce(1);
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

int main(int argc, char** argv) {
   int N = 1 << 24;
   int blockSize = 256;
   int gridSize = (N + blockSize - 1) / blockSize;

   float* h_input = (float*)malloc(N * sizeof(float));
   float* h_output = (float*)malloc(gridSize * sizeof(float));
   for (int i = 0; i < N; ++i)
      h_input[i] = 1.f;

   float* d_input = nullptr;
   float* d_output = nullptr;
   cudaMalloc(&d_input, N * sizeof(float));
   cudaMalloc(&d_output, gridSize * sizeof(float));

   cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);

   kernel_v0<<<gridSize, blockSize, blockSize * sizeof(float)>>>(d_input, d_output, N);

   cudaDeviceSynchronize();

   cudaMemcpy(h_output, d_output, gridSize * sizeof(float), cudaMemcpyDeviceToHost);

   float total_sum = 0.f;
   for (int i = 0; i < gridSize; ++i)
      total_sum += h_output[i];
   printf("Reduction Result: %f (Expected: %d)\n", total_sum, N);

   free(h_input), free(h_output);
   cudaFree(d_input), cudaFree(d_output);

   return 0;
}
