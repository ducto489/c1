#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ int find_chunk(int64_t linear_index, const int64_t* offsets, int num_chunks) {
  int left = 0;
  int right = num_chunks - 1;
  while (left <= right) {
    int mid = left + (right - left) / 2;
    int64_t start = offsets[mid];
    int64_t end = offsets[mid + 1];
    if (linear_index < start) {
      right = mid - 1;
    } else if (linear_index >= end) {
      left = mid + 1;
    } else {
      return mid;
    }
  }
  return -1;
}

}  // namespace

extern "C" __global__ void pack_activation_chunks(
    const float* const* inputs,
    const int64_t* offsets,
    int num_chunks,
    float* packed,
    int64_t total_elements) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t linear = index; linear < total_elements; linear += stride) {
    int chunk = find_chunk(linear, offsets, num_chunks);
    if (chunk >= 0) {
      packed[linear] = inputs[chunk][linear - offsets[chunk]];
    }
  }
}

extern "C" __global__ void unpack_activation_chunks(
    const float* packed,
    const int64_t* offsets,
    int num_chunks,
    float** outputs,
    int64_t total_elements) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t linear = index; linear < total_elements; linear += stride) {
    int chunk = find_chunk(linear, offsets, num_chunks);
    if (chunk >= 0) {
      outputs[chunk][linear - offsets[chunk]] = packed[linear];
    }
  }
}
