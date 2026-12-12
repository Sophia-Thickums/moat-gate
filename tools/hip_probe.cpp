// hip_probe.cpp — the question in one file: can this machine run HIP kernels,
// on which cards, today? A plain vector add, checked against the CPU.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        printf("no device\n"); return 2;
    }
    const int n = 1 << 20;
    float *a, *b, *c;
    hipMalloc(&a, n * sizeof(float));
    hipMalloc(&b, n * sizeof(float));
    hipMalloc(&c, n * sizeof(float));
    float* ha = (float*)malloc(n * sizeof(float));
    float* hb = (float*)malloc(n * sizeof(float));
    float* hc = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) { ha[i] = i * 0.5f; hb[i] = 1.0f - i * 0.25f; }
    hipMemcpy(a, ha, n * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(b, hb, n * sizeof(float), hipMemcpyHostToDevice);

    hipLaunchKernelGGL(vadd, dim3((n + 255) / 256), dim3(256), 0, 0, a, b, c, n);
    hipError_t e = hipDeviceSynchronize();
    hipMemcpy(hc, c, n * sizeof(float), hipMemcpyDeviceToHost);

    double maxerr = 0;
    for (int i = 0; i < n; i++) {
        float want = ha[i] + hb[i];
        double d = fabs((double)hc[i] - want);
        if (d > maxerr) maxerr = d;
    }
    printf("%s | gfx=%s | launch=%s | max err %.3e | %s\n",
           prop.name, prop.gcnArchName,
           hipGetErrorString(e), maxerr,
           (e == hipSuccess && maxerr < 1e-3) ? "PASS" : "FAIL");
    hipFree(a); hipFree(b); hipFree(c);
    free(ha); free(hb); free(hc);
    return (e == hipSuccess && maxerr < 1e-3) ? 0 : 1;
}
