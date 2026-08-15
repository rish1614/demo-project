/**
 * Matrix multiplication example — HPC for Deep Learning @ Unistra
 *
 * Builds two targets:
 *   matmul_cpu  — plain C++ (works on any node, no GPU needed)
 *   matmul_gpu  — CUDA kernel  (requires a GPU node)
 *
 * Build instructions:
 *   mkdir build && cd build
 *   cmake ..                    # CPU-only (default)
 *   cmake .. -DWITH_CUDA=ON     # CPU + GPU
 *   make
 *
 * On HPC (interactive GPU node):
 *   srun -p publicgpu --gres=gpu:1 -c 4 --pty bash
 *   module purge -s
 *   module load gcc/gcc-9 slurm/slurm cuda/cuda-10.2
 *   cmake .. -DWITH_CUDA=ON && make
 *   ./matmul_cpu
 *   ./matmul_gpu
 */

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>

// ── Helpers ───────────────────────────────────────────────────────────────────

static void fill_random(float* M, int rows, int cols, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < rows * cols; ++i)
        M[i] = dist(rng);
}

// ── CPU matrix multiplication  C = A * B  (row-major, naive O(n³)) ───────────

void matmul_cpu(const float* A, const float* B, float* C, int N) {
    // Zero output
    std::memset(C, 0, N * N * sizeof(float));
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < N; ++j)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
}

// ── CUDA section  (compiled only when WITH_CUDA is defined) ──────────────────

#ifdef WITH_CUDA

#include <cuda_runtime.h>

// Convenience macro — aborts on CUDA error
#define CUDA_CHECK(call)                                                    \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err)          \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";     \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

// Tile size for shared-memory kernel
#define TILE 16

/**
 * Tiled matrix multiplication kernel.
 * Each thread block computes a TILE×TILE sub-matrix of C.
 * Shared memory tiles dramatically reduce global memory bandwidth.
 */
__global__ void matmul_kernel(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int N)
{
    __shared__ float tA[TILE][TILE];
    __shared__ float tB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        // Load tiles cooperatively
        tA[threadIdx.y][threadIdx.x] = (row < N && t * TILE + threadIdx.x < N)
            ? A[row * N + t * TILE + threadIdx.x] : 0.0f;
        tB[threadIdx.y][threadIdx.x] = (col < N && t * TILE + threadIdx.y < N)
            ? B[(t * TILE + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k)
            acc += tA[threadIdx.y][k] * tB[k][threadIdx.x];
        __syncthreads();
    }

    if (row < N && col < N)
        C[row * N + col] = acc;
}

void run_gpu(int N) {
    size_t bytes = (size_t)N * N * sizeof(float);

    // Allocate host memory
    float* hA = new float[N * N];
    float* hB = new float[N * N];
    float* hC = new float[N * N];

    std::mt19937 rng(42);
    fill_random(hA, N, N, rng);
    fill_random(hB, N, N, rng);

    // Allocate device memory
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    // Copy H→D
    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    // Launch kernel
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    // Warm-up
    matmul_kernel<<<grid, block>>>(dA, dB, dC, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));

    matmul_kernel<<<grid, block>>>(dA, dB, dC, N);

    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    // Copy D→H
    CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));

    // Report
    double gflops = 2.0 * N * N * N / (ms * 1e-3) / 1e9;
    std::cout << "[GPU] N=" << N
              << "  time=" << ms << " ms"
              << "  GFLOPs=" << gflops << "\n";

    // Cleanup
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    delete[] hA; delete[] hB; delete[] hC;
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

#endif  // WITH_CUDA

// ── CPU runner ────────────────────────────────────────────────────────────────

void run_cpu(int N) {
    float* A = new float[N * N];
    float* B = new float[N * N];
    float* C = new float[N * N];

    std::mt19937 rng(42);
    fill_random(A, N, N, rng);
    fill_random(B, N, N, rng);

    auto t0 = std::chrono::high_resolution_clock::now();
    matmul_cpu(A, B, C, N);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double gflops = 2.0 * N * N * N / (ms * 1e-3) / 1e9;
    std::cout << "[CPU] N=" << N
              << "  time=" << ms << " ms"
              << "  GFLOPs=" << gflops << "\n";

    delete[] A; delete[] B; delete[] C;
}

// ── Entry point ───────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    int N = (argc > 1) ? std::atoi(argv[1]) : 512;
    std::cout << "Matrix multiplication  (" << N << "x" << N << ")\n";

#ifdef WITH_CUDA
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev == 0) {
        std::cerr << "No CUDA devices found — aborting GPU run.\n";
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "GPU: " << prop.name
              << "  SM " << prop.major << "." << prop.minor << "\n";
    run_gpu(N);
#else
    run_cpu(N);
#endif
    return 0;
}
