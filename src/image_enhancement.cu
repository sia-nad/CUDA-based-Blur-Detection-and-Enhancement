#include "../include/blur_detection.cuh"
#include "../include/image_enhancement.cuh"
#include "../include/utils.cuh"

#include <stdio.h>
#include <stdlib.h>

__constant__ float g_gaussian_kernel[25];

static const float h_gaussian_kernel[25] = {
    1.0f / 256.0f, 4.0f / 256.0f, 6.0f / 256.0f, 4.0f / 256.0f, 1.0f / 256.0f,
    4.0f / 256.0f, 16.0f / 256.0f, 24.0f / 256.0f, 16.0f / 256.0f, 4.0f / 256.0f,
    6.0f / 256.0f, 24.0f / 256.0f, 36.0f / 256.0f, 24.0f / 256.0f, 6.0f / 256.0f,
    4.0f / 256.0f, 16.0f / 256.0f, 24.0f / 256.0f, 16.0f / 256.0f, 4.0f / 256.0f,
    1.0f / 256.0f, 4.0f / 256.0f, 6.0f / 256.0f, 4.0f / 256.0f, 1.0f / 256.0f
};

static __device__ unsigned char clampByte(float value)
{
    if (value < 0.0f) {
        value = 0.0f;
    }
    if (value > 255.0f) {
        value = 255.0f;
    }
    return (unsigned char)(value + 0.5f);
}

/* Purpose: Apply a 5x5 Gaussian blur per RGB channel using constant memory and shared-memory tiling.
   Input/Output: device input image, device blurred image output.
   Block & Grid dimensions: 2D blocks of TILE_SIZE x TILE_SIZE over the image. */
__global__ void gaussianBlurKernel(const unsigned char* input, unsigned char* output,
                                   int width, int height, int channels)
{
    __shared__ unsigned char tile[(TILE_SIZE + 4) * (TILE_SIZE + 4) * 3];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * TILE_SIZE + tx;
    int y = blockIdx.y * TILE_SIZE + ty;
    int local_x;
    int local_y;
    int channel;

    for (local_y = ty; local_y < TILE_SIZE + 4; local_y += blockDim.y) {
        for (local_x = tx; local_x < TILE_SIZE + 4; local_x += blockDim.x) {
            int gx = blockIdx.x * TILE_SIZE + local_x - 2;
            int gy = blockIdx.y * TILE_SIZE + local_y - 2;

            if (gx < 0) {
                gx = 0;
            }
            if (gx >= width) {
                gx = width - 1;
            }
            if (gy < 0) {
                gy = 0;
            }
            if (gy >= height) {
                gy = height - 1;
            }

            for (channel = 0; channel < 3; ++channel) {
                int shared_index = ((local_y * (TILE_SIZE + 4)) + local_x) * 3 + channel;
                int global_index = (gy * width + gx) * channels + channel;
                tile[shared_index] = input[global_index];
            }
        }
    }

    __syncthreads();

    if (x < width && y < height) {
        for (channel = 0; channel < 3; ++channel) {
            float sum = 0.0f;
            int ky;
            int kx;

            for (ky = 0; ky < 5; ++ky) {
                for (kx = 0; kx < 5; ++kx) {
                    int shared_x = tx + kx;
                    int shared_y = ty + ky;
                    sum += g_gaussian_kernel[ky * 5 + kx] *
                           (float)tile[((shared_y * (TILE_SIZE + 4)) + shared_x) * 3 + channel];
                }
            }

            output[(y * width + x) * channels + channel] = clampByte(sum);
        }

        if (channels == 4) {
            output[(y * width + x) * channels + 3] = input[(y * width + x) * channels + 3];
        }
    }
}

/* Purpose: Apply unsharp masking from an original and Gaussian-blurred image.
   Input/Output: device original image input, device blurred image input, device sharpened output.
   Block & Grid dimensions: 1D blocks of 256 threads over width*height pixels. */
__global__ void unsharpMaskKernel(const unsigned char* original, const unsigned char* blurred,
                                  unsigned char* output, int width, int height, int channels)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pixels = width * height;

    if (idx < total_pixels) {
        int base = idx * channels;
        int channel;

        for (channel = 0; channel < 3; ++channel) {
            float original_value = (float)original[base + channel];
            float blurred_value = (float)blurred[base + channel];
            float sharpened = original_value + SHARPEN_AMOUNT * (original_value - blurred_value);
            output[base + channel] = clampByte(sharpened);
        }

        if (channels == 4) {
            output[base + 3] = original[base + 3];
        }
    }
}

/* Purpose: Apply a 3x3 high-pass sharpening filter directly on the image.
   Input/Output: device input image, device sharpened output image.
   Block & Grid dimensions: 2D blocks of TILE_SIZE x TILE_SIZE over the image. */
__global__ void highPassKernel(const unsigned char* input, unsigned char* output,
                               int width, int height, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int channel;

        for (channel = 0; channel < 3; ++channel) {
            int left_x = x - 1;
            int right_x = x + 1;
            int top_y = y - 1;
            int bottom_y = y + 1;
            float center;
            float left;
            float right;
            float top;
            float bottom;
            float value;

            if (left_x < 0) {
                left_x = 0;
            }
            if (right_x >= width) {
                right_x = width - 1;
            }
            if (top_y < 0) {
                top_y = 0;
            }
            if (bottom_y >= height) {
                bottom_y = height - 1;
            }

            center = (float)input[(y * width + x) * channels + channel];
            left = (float)input[(y * width + left_x) * channels + channel];
            right = (float)input[(y * width + right_x) * channels + channel];
            top = (float)input[(top_y * width + x) * channels + channel];
            bottom = (float)input[(bottom_y * width + x) * channels + channel];

            value = 5.0f * center - left - right - top - bottom;
            output[(y * width + x) * channels + channel] = clampByte(value);
        }

        if (channels == 4) {
            output[(y * width + x) * channels + 3] = input[(y * width + x) * channels + 3];
        }
    }
}

void enhanceImage(unsigned char* h_image, unsigned char* h_output,
                  int width, int height, int channels, int method)
{
    unsigned char* d_input = NULL;
    unsigned char* d_output = NULL;
    unsigned char* d_blurred = NULL;
    int total_pixels = width * height;
    int image_bytes = width * height * channels;
    int threads = 256;
    int blocks_1d = (total_pixels + threads - 1) / threads;
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim((width + TILE_SIZE - 1) / TILE_SIZE, (height + TILE_SIZE - 1) / TILE_SIZE);

    checkCudaError(cudaMemcpyToSymbol(g_gaussian_kernel, h_gaussian_kernel, sizeof(h_gaussian_kernel)));

    checkCudaError(cudaMalloc((void**)&d_input, (size_t)image_bytes));
    checkCudaError(cudaMalloc((void**)&d_output, (size_t)image_bytes));
    checkCudaError(cudaMemcpy(d_input, h_image, (size_t)image_bytes, cudaMemcpyHostToDevice));

    if (method == 0) {
        checkCudaError(cudaMalloc((void**)&d_blurred, (size_t)image_bytes));
        gaussianBlurKernel<<<grid_dim, block_dim>>>(d_input, d_blurred, width, height, channels);
        checkCudaError(cudaGetLastError());
        unsharpMaskKernel<<<blocks_1d, threads>>>(d_input, d_blurred, d_output, width, height, channels);
        checkCudaError(cudaGetLastError());
    } else {
        highPassKernel<<<grid_dim, block_dim>>>(d_input, d_output, width, height, channels);
        checkCudaError(cudaGetLastError());
    }

    checkCudaError(cudaDeviceSynchronize());
    checkCudaError(cudaMemcpy(h_output, d_output, (size_t)image_bytes, cudaMemcpyDeviceToHost));

    if (d_blurred != NULL) {
        checkCudaError(cudaFree(d_blurred));
    }
    checkCudaError(cudaFree(d_output));
    checkCudaError(cudaFree(d_input));
}
