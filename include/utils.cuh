#ifndef UTILS_CUH
#define UTILS_CUH

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

void startTimer(void);
float stopTimer(void);

void startCpuTimer(void);
double stopCpuTimer(void);

unsigned char* loadImage(const char* path, int* width, int* height, int* channels);
void saveImage(const char* path, unsigned char* data, int width, int height, int channels);
void freeImage(unsigned char* data);

float computePSNR(unsigned char* original, unsigned char* enhanced, int totalBytes);

void __checkCudaError(cudaError_t err, const char* file, int line);
#define checkCudaError(err) __checkCudaError(err, __FILE__, __LINE__)

#ifdef __cplusplus
}
#endif

#endif
