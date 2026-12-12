// hipblas_probe.cpp — the library-level question: do pretuned BLAS kernels
// (the part real ML frameworks lean on) work on this card today?
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

int main() {
    int dev = 0; hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { printf("no device\n"); return 2; }
    const int n = 512;
    std::vector<float> ha(n*n), hb(n*n), hc(n*n);
    for (int i = 0; i < n*n; i++) { ha[i] = (i % 7) * 0.25f; hb[i] = (i % 5) * 0.5f; }

    float *a, *b, *c;
    hipMalloc(&a, sizeof(float)*n*n); hipMalloc(&b, sizeof(float)*n*n); hipMalloc(&c, sizeof(float)*n*n);
    hipMemcpy(a, ha.data(), sizeof(float)*n*n, hipMemcpyHostToDevice);
    hipMemcpy(b, hb.data(), sizeof(float)*n*n, hipMemcpyHostToDevice);

    hipblasHandle_t h{};
    hipblasStatus_t st = hipblasCreate(&h);
    if (st != HIPBLAS_STATUS_SUCCESS) { printf("%s | hipblasCreate failed: %d\n", prop.name, (int)st); return 1; }
    const float alpha = 1.f, beta = 0.f;
    st = hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n,
                      &alpha, a, n, b, n, &beta, c, n);
    hipError_t e = hipDeviceSynchronize();
    if (st != HIPBLAS_STATUS_SUCCESS || e != hipSuccess) {
        printf("%s | gfx=%s | sgemm status %d | sync %s\n", prop.name, prop.gcnArchName, (int)st, hipGetErrorString(e));
        return 1;
    }
    hipMemcpy(hc.data(), c, sizeof(float)*n*n, hipMemcpyDeviceToHost);
    // spot-check a few elements against a CPU dot product
    // hipBLAS is column-major: A(r,k) lives at r + k*n, B(k,col) at k + col*n,
    // C(r,col) at r + col*n. The first version of this check used row-major
    // indexing and "failed" a correct GEMM — the transposed-reference trap.
    double worst = 0;
    for (int r : {0, 17, 255, 511}) {
        for (int col : {0, 33, 300, 511}) {
            double acc = 0;
            for (int k = 0; k < n; k++) acc += (double)ha[r + k*n] * hb[k + col*n];
            worst = fmax(worst, fabs(hc[r + col*n] - acc));
        }
    }
    printf("%s | gfx=%s | sgemm ok | worst spot err %.3e | %s\n",
           prop.name, prop.gcnArchName, worst, worst < 1.0 ? "PASS" : "FAIL");
    return worst < 1.0 ? 0 : 1;
}
