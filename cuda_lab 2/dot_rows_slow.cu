// Variant 2 (simple version): scalar product of corresponding rows of two matrices.
// One thread computes one row. No shared memory, no coalescing.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#ifndef WARMUP
#define WARMUP 50
#endif

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_),        \
                   __FILE__, __LINE__);                                        \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#ifndef BLOCK
#define BLOCK 32
#endif

// One thread per row: thread walks one row of A and one row of B sequentially.
__global__ __launch_bounds__(BLOCK) void dotRowsSlow(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const float* a = A + (size_t)row * cols;
    const float* b = B + (size_t)row * cols;

    float sum = 0.0f;
    for (int j = 0; j < cols; ++j) sum += a[j] * b[j];
    C[row] = sum;
}

int main(int argc, char** argv) {
    int rows = (argc > 1) ? atoi(argv[1]) : 4096;
    int cols = (argc > 2) ? atoi(argv[2]) : 4096;
    int iters = (argc > 3) ? atoi(argv[3]) : 5;
    unsigned seed = (argc > 4) ? (unsigned)strtoul(argv[4], nullptr, 10) : 12345u;
    const int block = BLOCK;

    size_t n = (size_t)rows * cols;
    size_t bytesAB = n * sizeof(float);
    size_t bytesC = (size_t)rows * sizeof(float);

    // ---- random input data on CPU ----
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hA(n), hB(n);
    for (size_t i = 0; i < n; ++i) {
        hA[i] = dist(gen);
        hB[i] = dist(gen);
    }

    // ---- CPU reference ----
    std::vector<float> hCref(rows), hC(rows);
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        const float* a = hA.data() + (size_t)r * cols;
        const float* b = hB.data() + (size_t)r * cols;
        for (int j = 0; j < cols; ++j) acc += (double)a[j] * (double)b[j];
        hCref[r] = (float)acc;
    }

    // ---- device buffers ----
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytesAB));
    CUDA_CHECK(cudaMalloc(&dB, bytesAB));
    CUDA_CHECK(cudaMalloc(&dC, bytesC));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytesAB, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytesAB, cudaMemcpyHostToDevice));

    int grid = (rows + block - 1) / block;

    // ---- warmup ----
    // warmup: not included in the measured interval (clock ramp-up)
    for (int i = 0; i < WARMUP; ++i)
        dotRowsSlow<<<grid, block>>>(dA, dB, dC, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- timing with CUDA events ----
    // exactly `iters` measured iterations; per-iteration events allow median
    std::vector<cudaEvent_t> ev(iters + 1);
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(ev[0]));
    for (int i = 0; i < iters; ++i) {
        dotRowsSlow<<<grid, block>>>(dA, dB, dC, rows, cols);
        CUDA_CHECK(cudaEventRecord(ev[i + 1]));
    }
    CUDA_CHECK(cudaEventSynchronize(ev[iters]));
    std::vector<double> t(iters);
    double msTotal = 0.0;
    for (int i = 0; i < iters; ++i) {
        float d = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&d, ev[i], ev[i + 1]));
        t[i] = d;
        msTotal += d;
    }
    for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
    std::vector<double> sorted = t;
    std::sort(sorted.begin(), sorted.end());
    const double msMedian = sorted[iters / 2];
    const double ms = msTotal / iters;

    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytesC, cudaMemcpyDeviceToHost));

    // ---- correctness check ----
    double maxAbs = 0.0;
    for (int r = 0; r < rows; ++r)
        maxAbs = fmax(maxAbs, fabs((double)hC[r] - (double)hCref[r]));
    double tol = 1e-3 * (cols / 64.0);
    bool ok = maxAbs <= tol;

    double gflop = 2.0 * (double)rows * (double)cols / 1e9;
    double gbytes = (double)(2 * bytesAB + bytesC) / 1e9;

    printf("dot_rows_slow: rows=%d cols=%d iters=%d seed=%u\n", rows, cols, iters, seed);
    printf("launch: grid=%d block=%d\n", grid, block);
    printf("iterations (ms):");
    for (double v : t) printf(" %.4f", v);
    printf("\n");
    printf("kernel time: median %.4f ms, mean %.4f ms, min %.4f ms\n",
           msMedian, ms, sorted.front());
    printf("throughput: %.2f GFLOP/s, %.2f GB/s\n", gflop / (msMedian * 1e-3), gbytes / (msMedian * 1e-3));
    printf("check: max abs err = %.6g (tol %.6g) -> %s\n", maxAbs, tol,
           ok ? "PASSED" : "FAILED");

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return ok ? 0 : 2;
}
