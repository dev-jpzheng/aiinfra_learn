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

#if 0
__global__ void kernel_v3(const float* __restrict__ input, float* __restrict__ output, int N) {
   extern __shared__ float smem[];
   int tid = threadIdx.x;
   itn gid = blockIdx.x * blockDim.x * 2 + threadIdx.x;
   float val = 0.f;
   if (gid < N)
      val += input[gid];
   if (gid + blockDim.x < N)
      val += input[gid];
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
#endif // 0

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
