#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/device_free.h>
#include <thrust/device_malloc.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>

#include "CycleTimer.h"

#define THREADS_PER_BLOCK 256

// helper function to round an integer up to the next power of 2
static inline int nextPow2(int n) {
  n--;
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  n++;
  return n;
}

__global__ void upSweepKernel(int *input, int stride, int N) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < N && ((index + 1) % (2 * stride) == 0)) {
    input[index] = input[index] + input[index - stride];
  }
}

__global__ void downSweepKernel(int *input, int stride, int N) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < N && ((index + 1) % (2 * stride) == 0)) {
    int temp = input[index - stride];
    input[index - stride] = input[index];
    input[index] += temp;
  }
}

// exclusive_scan --
//
// Implementation of an exclusive scan on global memory array `input`,
// with results placed in global memory `result`.
//
// N is the logical size of the input and output arrays, however
// students can assume that both the start and result arrays we
// allocated with next power-of-two sizes as described by the comments
// in cudaScan().  This is helpful, since your parallel scan
// will likely write to memory locations beyond N, but of course not
// greater than N rounded up to the next power of 2.
//
// Also, as per the comments in cudaScan(), you can implement an
// "in-place" scan, since the timing harness makes a copy of input and
// places it in result
void exclusive_scan(int *input, int N, int *result) {

  // CS149 TODO:
  //
  // Implement your exclusive scan implementation here.  Keep in
  // mind that although the arguments to this function are device
  // allocated arrays, this is a function that is running in a thread
  // on the CPU.  Your implementation will need to make multiple calls
  // to CUDA kernel functions (that you must write) to implement the
  // scan.

  cudaMemcpy(result, input, N * sizeof(int), cudaMemcpyDeviceToDevice);

  const int threadsPerBlock = 512;
  const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;
  for (int stride = 1; stride <= N / 2; stride *= 2) {
    upSweepKernel<<<blocks, threadsPerBlock>>>(result, stride, N);
  }

  cudaMemset(result + (N - 1), 0, sizeof(*input));

  for (int stride = N / 2; stride >= 1; stride /= 2) {
    downSweepKernel<<<blocks, threadsPerBlock>>>(result, stride, N);
  }
}

//
// cudaScan --
//
// This function is a timing wrapper around the student's
// implementation of scan - it copies the input to the GPU
// and times the invocation of the exclusive_scan() function
// above. Students should not modify it.
double cudaScan(int *inarray, int *end, int *resultarray) {
  int *device_result;
  int *device_input;
  int N = end - inarray;

  // This code rounds the arrays provided to exclusive_scan up
  // to a power of 2, but elements after the end of the original
  // input are left uninitialized and not checked for correctness.
  //
  // Student implementations of exclusive_scan may assume an array's
  // allocated length is a power of 2 for simplicity. This will
  // result in extra work on non-power-of-2 inputs, but it's worth
  // the simplicity of a power of two only solution.

  int rounded_length = nextPow2(end - inarray);

  cudaMalloc((void **)&device_result, sizeof(int) * rounded_length);
  cudaMalloc((void **)&device_input, sizeof(int) * rounded_length);

  // For convenience, both the input and output vectors on the
  // device are initialized to the input values. This means that
  // students are free to implement an in-place scan on the result
  // vector if desired.  If you do this, you will need to keep this
  // in mind when calling exclusive_scan from find_repeats.
  cudaMemset(device_input, 0, rounded_length * sizeof(int));
  cudaMemcpy(device_input, inarray, (end - inarray) * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemset(device_result, 0, rounded_length * sizeof(int));
  cudaMemcpy(device_result, inarray, (end - inarray) * sizeof(int),
             cudaMemcpyHostToDevice);

  double startTime = CycleTimer::currentSeconds();

  exclusive_scan(device_input, rounded_length, device_result);

  // Wait for completion
  cudaDeviceSynchronize();
  double endTime = CycleTimer::currentSeconds();

  cudaMemcpy(resultarray, device_result, (end - inarray) * sizeof(int),
             cudaMemcpyDeviceToHost);

  double overallDuration = endTime - startTime;
  return overallDuration;
}

// cudaScanThrust --
//
// Wrapper around the Thrust library's exclusive scan function
// As above in cudaScan(), this function copies the input to the GPU
// and times only the execution of the scan itself.
//
// Students are not expected to produce implementations that achieve
// performance that is competition to the Thrust version, but it is fun to try.
double cudaScanThrust(int *inarray, int *end, int *resultarray) {

  int length = end - inarray;
  thrust::device_ptr<int> d_input = thrust::device_malloc<int>(length);
  thrust::device_ptr<int> d_output = thrust::device_malloc<int>(length);

  cudaMemcpy(d_input.get(), inarray, length * sizeof(int),
             cudaMemcpyHostToDevice);

  double startTime = CycleTimer::currentSeconds();

  thrust::exclusive_scan(d_input, d_input + length, d_output);

  cudaDeviceSynchronize();
  double endTime = CycleTimer::currentSeconds();

  cudaMemcpy(resultarray, d_output.get(), length * sizeof(int),
             cudaMemcpyDeviceToHost);

  thrust::device_free(d_input);
  thrust::device_free(d_output);

  double overallDuration = endTime - startTime;
  return overallDuration;
}

__global__ void collectFlagsKernel(int *input, int N, int *flag) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= N)
    return;
  flag[index] = (index < N - 1 && input[index] == input[index + 1]) ? 1 : 0;
}

__global__ void scatterIndicesKernel(int *flag, int *position, int N,
                                     int *output) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= N)
    return;
  if (flag[index] == 1) {
    output[position[index]] = index;
  }
}

// find_repeats --
//
// Given an array of integers `device_input`, returns an array of all
// indices `i` for which `device_input[i] == device_input[i+1]`.
//
// Returns the total number of pairs found
int find_repeats(int *device_input, int length, int *device_output) {

  // CS149 TODO:
  //
  // Implement this function. You will probably want to
  // make use of one or more calls to exclusive_scan(), as well as
  // additional CUDA kernel launches.
  //
  // Note: As in the scan code, the calling code ensures that
  // allocated arrays are a power of 2 in size, so you can use your
  // exclusive_scan function with them. However, your implementation
  // must ensure that the results of find_repeats are correct given
  // the actual array length.
  int *d_flags;
  int *d_positions;
  int rounded_length = nextPow2(length);

  cudaMalloc(&d_flags, rounded_length * sizeof(int));
  cudaMalloc(&d_positions, rounded_length * sizeof(int));

  // Initialize all flags, including padding, to zero.
  cudaMemset(d_flags, 0, rounded_length * sizeof(int));

  const int threadsPerBlock = 512;
  const int blocks = (length + threadsPerBlock - 1) / threadsPerBlock;

  // Generate flags for actual input elements.
  collectFlagsKernel<<<blocks, threadsPerBlock>>>(device_input, length,
                                                  d_flags);

  // Scan the entire padded array.
  exclusive_scan(d_flags, rounded_length, d_positions);

  //
  int last_position;
  cudaMemcpy(&last_position, d_positions + length - 1, sizeof(int),
             cudaMemcpyDeviceToHost);

  printf("last_position = %d\n", last_position);

  int h_flags[20];

  cudaMemcpy(h_flags, d_flags, 20 * sizeof(int), cudaMemcpyDeviceToHost);

  printf("flags: ");
  for (int i = 0; i < 20; i++)
    printf("%d ", h_flags[i]);
  printf("\n");
  //

  // Last actual position contains the total number of matches.
  int num_pairs;
  cudaMemcpy(&num_pairs, d_positions + (length - 1), sizeof(int),
             cudaMemcpyDeviceToHost);

  printf("DEBUG: length=%d, num_pairs=%d\n", length, num_pairs);

  scatterIndicesKernel<<<blocks, threadsPerBlock>>>(d_flags, d_positions,
                                                    length, device_output);

  cudaFree(d_flags);
  cudaFree(d_positions);

  return num_pairs;
}

//
// cudaFindRepeats --
//
// Timing wrapper around find_repeats. You should not modify this function.
double cudaFindRepeats(int *input, int length, int *output,
                       int *output_length) {

  int *device_input;
  int *device_output;
  int rounded_length = nextPow2(length);

  cudaMalloc((void **)&device_input, rounded_length * sizeof(int));
  cudaMalloc((void **)&device_output, rounded_length * sizeof(int));
  cudaMemcpy(device_input, input, length * sizeof(int), cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  double startTime = CycleTimer::currentSeconds();

  int result = find_repeats(device_input, length, device_output);

  cudaDeviceSynchronize();
  double endTime = CycleTimer::currentSeconds();

  // set output count and results array
  *output_length = result;
  cudaMemcpy(output, device_output, length * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaFree(device_input);
  cudaFree(device_output);

  float duration = endTime - startTime;
  return duration;
}

void printCudaInfo() {
  int deviceCount = 0;
  cudaError_t err = cudaGetDeviceCount(&deviceCount);

  printf("---------------------------------------------------------\n");
  printf("Found %d CUDA devices\n", deviceCount);

  for (int i = 0; i < deviceCount; i++) {
    cudaDeviceProp deviceProps;
    cudaGetDeviceProperties(&deviceProps, i);
    printf("Device %d: %s\n", i, deviceProps.name);
    printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
    printf("   Global mem: %.0f MB\n",
           static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
    printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
  }
  printf("---------------------------------------------------------\n");
}
