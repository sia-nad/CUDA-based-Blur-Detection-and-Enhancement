#include "../include/utils.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define STB_IMAGE_IMPLEMENTATION
#include "../include/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb_image_write.h"

static cudaEvent_t g_start_event = (cudaEvent_t)0;
static cudaEvent_t g_stop_event = (cudaEvent_t)0;
static clock_t g_cpu_start = 0;

void __checkCudaError(cudaError_t err, const char* file, int line)
{
    if (err != cudaSuccess) {
        printf("CUDA error at %s:%d -> %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

void startTimer(void)
{
    if (g_start_event == (cudaEvent_t)0) {
        checkCudaError(cudaEventCreate(&g_start_event));
    }
    if (g_stop_event == (cudaEvent_t)0) {
        checkCudaError(cudaEventCreate(&g_stop_event));
    }

    checkCudaError(cudaEventRecord(g_start_event, 0));
}

float stopTimer(void)
{
    float elapsed_ms = 0.0f;

    checkCudaError(cudaEventRecord(g_stop_event, 0));
    checkCudaError(cudaEventSynchronize(g_stop_event));
    checkCudaError(cudaEventElapsedTime(&elapsed_ms, g_start_event, g_stop_event));

    return elapsed_ms;
}

void startCpuTimer(void)
{
    g_cpu_start = clock();
}

double stopCpuTimer(void)
{
    clock_t end_time = clock();
    return ((double)(end_time - g_cpu_start) * 1000.0) / (double)CLOCKS_PER_SEC;
}

unsigned char* loadImage(const char* path, int* width, int* height, int* channels)
{
    unsigned char* data = stbi_load(path, width, height, channels, 0);
    if (data == NULL) {
        printf("Failed to load image: %s\n", path);
    }
    return data;
}

void saveImage(const char* path, unsigned char* data, int width, int height, int channels)
{
    int stride = width * channels;
    int result = stbi_write_png(path, width, height, channels, data, stride);
    if (result == 0) {
        printf("Failed to save image: %s\n", path);
        exit(EXIT_FAILURE);
    }
}

void freeImage(unsigned char* data)
{
    if (data != NULL) {
        stbi_image_free((void*)data);
    }
}

float computePSNR(unsigned char* original, unsigned char* enhanced, int totalBytes)
{
    int i = 0;
    double mse = 0.0;

    if (totalBytes <= 0) {
        printf("PSNR: invalid image size\n");
        return 0.0f;
    }

    for (i = 0; i < totalBytes; ++i) {
        double diff = (double)original[i] - (double)enhanced[i];
        mse += diff * diff;
    }

    mse /= (double)totalBytes;

    if (mse == 0.0) {
        printf("PSNR: infinite (images are identical)\n");
        return INFINITY;
    }

    {
        float psnr = 10.0f * log10f((255.0f * 255.0f) / (float)mse);
        printf("PSNR: %.3f dB\n", psnr);
        return psnr;
    }
}
