#include "../include/blur_detection.cuh"
#include "../include/utils.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static float g_blur_threshold = BLUR_THRESHOLD;

void setBlurThreshold(float threshold)
{
    g_blur_threshold = threshold;
}

float getBlurThreshold(void)
{
    return g_blur_threshold;
}

/* Purpose: Convert RGB/RGBA image data to grayscale on the GPU.
   Input/Output: device unsigned char image input, device float grayscale output.
   Block & Grid dimensions: 1D blocks of 256 threads over width*height pixels. */
__global__ void grayscaleKernel(const unsigned char* input, float* gray,
                                int width, int height, int channels)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = width * height;

    if (idx < total_pixels) {
        int base = idx * channels;
        float r = (float)input[base + 0];
        float g = (float)input[base + 1];
        float b = (float)input[base + 2];
        gray[idx] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
}

/* Purpose: Apply a 3x3 Laplacian filter using shared-memory tiling.
   Input/Output: device grayscale input, device float Laplacian response output.
   Block & Grid dimensions: 2D blocks of TILE_SIZE x TILE_SIZE over the image. */
__global__ void laplacianKernel(const float* gray, float* laplacian, int width, int height)
{
    __shared__ float tile[TILE_SIZE + 2][TILE_SIZE + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * TILE_SIZE + tx;
    int y = blockIdx.y * TILE_SIZE + ty;
    int clamped_x = x;
    int clamped_y = y;

    if (clamped_x >= width) {
        clamped_x = width - 1;
    }
    if (clamped_y >= height) {
        clamped_y = height - 1;
    }

    tile[ty + 1][tx + 1] = gray[clamped_y * width + clamped_x];

    if (tx == 0) {
        int left_x = x - 1;
        if (left_x < 0) {
            left_x = 0;
        }
        tile[ty + 1][0] = gray[clamped_y * width + left_x];
    }
    if (tx == TILE_SIZE - 1) {
        int right_x = x + 1;
        if (right_x >= width) {
            right_x = width - 1;
        }
        tile[ty + 1][TILE_SIZE + 1] = gray[clamped_y * width + right_x];
    }
    if (ty == 0) {
        int top_y = y - 1;
        if (top_y < 0) {
            top_y = 0;
        }
        tile[0][tx + 1] = gray[top_y * width + clamped_x];
    }
    if (ty == TILE_SIZE - 1) {
        int bottom_y = y + 1;
        if (bottom_y >= height) {
            bottom_y = height - 1;
        }
        tile[TILE_SIZE + 1][tx + 1] = gray[bottom_y * width + clamped_x];
    }

    if (tx == 0 && ty == 0) {
        int left_x = x - 1;
        int top_y = y - 1;
        if (left_x < 0) {
            left_x = 0;
        }
        if (top_y < 0) {
            top_y = 0;
        }
        tile[0][0] = gray[top_y * width + left_x];
    }
    if (tx == TILE_SIZE - 1 && ty == 0) {
        int right_x = x + 1;
        int top_y = y - 1;
        if (right_x >= width) {
            right_x = width - 1;
        }
        if (top_y < 0) {
            top_y = 0;
        }
        tile[0][TILE_SIZE + 1] = gray[top_y * width + right_x];
    }
    if (tx == 0 && ty == TILE_SIZE - 1) {
        int left_x = x - 1;
        int bottom_y = y + 1;
        if (left_x < 0) {
            left_x = 0;
        }
        if (bottom_y >= height) {
            bottom_y = height - 1;
        }
        tile[TILE_SIZE + 1][0] = gray[bottom_y * width + left_x];
    }
    if (tx == TILE_SIZE - 1 && ty == TILE_SIZE - 1) {
        int right_x = x + 1;
        int bottom_y = y + 1;
        if (right_x >= width) {
            right_x = width - 1;
        }
        if (bottom_y >= height) {
            bottom_y = height - 1;
        }
        tile[TILE_SIZE + 1][TILE_SIZE + 1] = gray[bottom_y * width + right_x];
    }

    __syncthreads();

    if (x < width && y < height) {
        float center = tile[ty + 1][tx + 1];
        float top = tile[ty][tx + 1];
        float bottom = tile[ty + 2][tx + 1];
        float left = tile[ty + 1][tx];
        float right = tile[ty + 1][tx + 2];
        laplacian[y * width + x] = top + bottom + left + right - 4.0f * center;
    }
}

/* Purpose: Reduce an input float array to per-block partial sums.
   Input/Output: device input array, device partial-sum output array.
   Block & Grid dimensions: 1D blocks of 256 threads over the linear buffer. */
__global__ void reduceSumKernel(const float* input, float* partial, int n)
{
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float value = 0.0f;

    if (idx < n) {
        value = input[idx];
    }

    sdata[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

/* Purpose: Reduce squared differences from a supplied mean to per-block partial sums.
   Input/Output: device input array, mean scalar, device partial variance sums.
   Block & Grid dimensions: 1D blocks of 256 threads over the linear buffer. */
__global__ void reduceVarianceKernel(const float* input, float* partial, float mean, int n)
{
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float value = 0.0f;

    if (idx < n) {
        float diff = input[idx] - mean;
        value = diff * diff;
    }

    sdata[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}

static float reduceOnHost(float* d_input, int n, int variance_mode, float mean)
{
    const int threads = 256;
    int blocks = (n + threads - 1) / threads;
    float* d_partial = NULL;
    float* h_partial = NULL;
    float total = 0.0f;
    int i = 0;

    checkCudaError(cudaMalloc((void**)&d_partial, (size_t)blocks * sizeof(float)));

    if (variance_mode != 0) {
        reduceVarianceKernel<<<blocks, threads>>>(d_input, d_partial, mean, n);
    } else {
        reduceSumKernel<<<blocks, threads>>>(d_input, d_partial, n);
    }

    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());

    h_partial = (float*)malloc((size_t)blocks * sizeof(float));
    if (h_partial == NULL) {
        printf("Failed to allocate host reduction buffer\n");
        exit(EXIT_FAILURE);
    }

    checkCudaError(cudaMemcpy(h_partial, d_partial, (size_t)blocks * sizeof(float),
                              cudaMemcpyDeviceToHost));

    for (i = 0; i < blocks; ++i) {
        total += h_partial[i];
    }

    free(h_partial);
    checkCudaError(cudaFree(d_partial));

    return total;
}

float detectBlur(unsigned char* h_image, int width, int height, int channels)
{
    unsigned char* d_image = NULL;
    float* d_gray = NULL;
    float* d_laplacian = NULL;
    int total_pixels = width * height;
    int image_bytes = width * height * channels;
    int threads = 256;
    int blocks_1d = (total_pixels + threads - 1) / threads;
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((width + TILE_SIZE - 1) / TILE_SIZE, (height + TILE_SIZE - 1) / TILE_SIZE);
    float sum = 0.0f;
    float mean = 0.0f;
    float variance_sum = 0.0f;
    float variance = 0.0f;

    checkCudaError(cudaMalloc((void**)&d_image, (size_t)image_bytes));
    checkCudaError(cudaMalloc((void**)&d_gray, (size_t)total_pixels * sizeof(float)));
    checkCudaError(cudaMalloc((void**)&d_laplacian, (size_t)total_pixels * sizeof(float)));

    checkCudaError(cudaMemcpy(d_image, h_image, (size_t)image_bytes, cudaMemcpyHostToDevice));

    grayscaleKernel<<<blocks_1d, threads>>>(d_image, d_gray, width, height, channels);
    checkCudaError(cudaGetLastError());

    laplacianKernel<<<grid_dim, block_dim>>>(d_gray, d_laplacian, width, height);
    checkCudaError(cudaGetLastError());
    checkCudaError(cudaDeviceSynchronize());

    sum = reduceOnHost(d_laplacian, total_pixels, 0, 0.0f);
    mean = sum / (float)total_pixels;

    variance_sum = reduceOnHost(d_laplacian, total_pixels, 1, mean);
    variance = variance_sum / (float)total_pixels;

    if (variance < g_blur_threshold) {
        printf("GPU blur label: BLURRED\n");
    } else {
        printf("GPU blur label: SHARP\n");
    }

    checkCudaError(cudaFree(d_laplacian));
    checkCudaError(cudaFree(d_gray));
    checkCudaError(cudaFree(d_image));

    return variance;
}
