// Verification harness: calls the EXACT dotRowsShared kernel from
// dot_rows_shared.cu on data supplied by the Triton script.
// The original main() is renamed away, so the launch configuration and the
// kernel body stay identical to the C++ version.
#define main original_main
#include "dot_rows_shared.cu"
#undef main

#include <fstream>
#include <string>

static std::vector<float> readRaw(const std::string& path, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    std::vector<float> v(count);
    f.read(reinterpret_cast<char*>(v.data()), count * sizeof(float));
    if (!f) { fprintf(stderr, "short read %s\n", path.c_str()); exit(1); }
    return v;
}

static void writeRaw(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

int main(int argc, char** argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s A.f32 B.f32 C.f32 rows cols seed\n", argv[0]);
        return 1;
    }
    const char* aPath = argv[1], *bPath = argv[2], *cPath = argv[3];
    int rows = atoi(argv[4]);
    int cols = atoi(argv[5]);
    unsigned seed = (unsigned)strtoul(argv[6], nullptr, 10);
    (void)seed;

    const size_t n = (size_t)rows * cols;
    std::vector<float> hA = readRaw(aPath, n);
    std::vector<float> hB = readRaw(bPath, n);
    std::vector<float> hC(rows);

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, (size_t)rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const int warps_per_block = BLOCK / 32;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    dotRowsShared<<<grid, BLOCK>>>(dA, dB, dC, rows, cols);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, (size_t)rows * sizeof(float),
                          cudaMemcpyDeviceToHost));

    writeRaw(cPath, hC);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    printf("check_shared: grid=%d block=%d rows=%d cols=%d\n", grid, BLOCK, rows, cols);
    return 0;
}
