#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define BLUR_THRESHOLD 100.0f

static float g_cpu_blur_threshold = BLUR_THRESHOLD;

void cpuSetBlurThreshold(float threshold)
{
    g_cpu_blur_threshold = threshold;
}

float cpuDetectBlur(unsigned char* image, int width, int height, int channels)
{
    clock_t start_time = clock();
    float* gray = NULL;
    float* laplacian = NULL;
    int total_pixels = width * height;
    int x;
    int y;
    float sum = 0.0f;
    float mean = 0.0f;
    float variance_sum = 0.0f;
    float variance = 0.0f;

    gray = (float*)malloc((size_t)total_pixels * sizeof(float));
    laplacian = (float*)malloc((size_t)total_pixels * sizeof(float));

    if (gray == NULL || laplacian == NULL) {
        printf("CPU blur detection allocation failed\n");
        exit(EXIT_FAILURE);
    }

    for (y = 0; y < height; ++y) {
        for (x = 0; x < width; ++x) {
            int idx = y * width + x;
            int base = idx * channels;
            float r = (float)image[base + 0];
            float g = (float)image[base + 1];
            float b = (float)image[base + 2];
            gray[idx] = 0.299f * r + 0.587f * g + 0.114f * b;
        }
    }

    for (y = 0; y < height; ++y) {
        for (x = 0; x < width; ++x) {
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

            center = gray[y * width + x];
            left = gray[y * width + left_x];
            right = gray[y * width + right_x];
            top = gray[top_y * width + x];
            bottom = gray[bottom_y * width + x];
            value = top + bottom + left + right - 4.0f * center;
            laplacian[y * width + x] = value;
            sum += value;
        }
    }

    mean = sum / (float)total_pixels;

    for (y = 0; y < total_pixels; ++y) {
        float diff = laplacian[y] - mean;
        variance_sum += diff * diff;
    }

    variance = variance_sum / (float)total_pixels;

    if (variance < g_cpu_blur_threshold) {
        printf("CPU: BLURRED\n");
    } else {
        printf("CPU: SHARP\n");
    }

    printf("CPU blur detection time: %.3f ms\n",
           ((double)(clock() - start_time) * 1000.0) / (double)CLOCKS_PER_SEC);

    free(laplacian);
    free(gray);

    return variance;
}
