#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SHARPEN_AMOUNT 1.5f

static unsigned char clampCpuByte(float value)
{
    if (value < 0.0f) {
        value = 0.0f;
    }
    if (value > 255.0f) {
        value = 255.0f;
    }
    return (unsigned char)(value + 0.5f);
}

void cpuEnhanceImage(unsigned char* image, unsigned char* output,
                     int width, int height, int channels, int method)
{
    clock_t start_time = clock();
    int x;
    int y;

    if (method == 0) {
        static const float gaussian[25] = {
            1.0f / 256.0f, 4.0f / 256.0f, 6.0f / 256.0f, 4.0f / 256.0f, 1.0f / 256.0f,
            4.0f / 256.0f, 16.0f / 256.0f, 24.0f / 256.0f, 16.0f / 256.0f, 4.0f / 256.0f,
            6.0f / 256.0f, 24.0f / 256.0f, 36.0f / 256.0f, 24.0f / 256.0f, 6.0f / 256.0f,
            4.0f / 256.0f, 16.0f / 256.0f, 24.0f / 256.0f, 16.0f / 256.0f, 4.0f / 256.0f,
            1.0f / 256.0f, 4.0f / 256.0f, 6.0f / 256.0f, 4.0f / 256.0f, 1.0f / 256.0f
        };
        unsigned char* blurred = (unsigned char*)malloc((size_t)width * height * channels);

        if (blurred == NULL) {
            printf("CPU enhancement allocation failed\n");
            exit(EXIT_FAILURE);
        }

        for (y = 0; y < height; ++y) {
            for (x = 0; x < width; ++x) {
                int channel;

                for (channel = 0; channel < 3; ++channel) {
                    float sum = 0.0f;
                    int ky;
                    int kx;

                    for (ky = -2; ky <= 2; ++ky) {
                        for (kx = -2; kx <= 2; ++kx) {
                            int sample_x = x + kx;
                            int sample_y = y + ky;

                            if (sample_x < 0) {
                                sample_x = 0;
                            }
                            if (sample_x >= width) {
                                sample_x = width - 1;
                            }
                            if (sample_y < 0) {
                                sample_y = 0;
                            }
                            if (sample_y >= height) {
                                sample_y = height - 1;
                            }

                            sum += gaussian[(ky + 2) * 5 + (kx + 2)] *
                                   (float)image[(sample_y * width + sample_x) * channels + channel];
                        }
                    }

                    blurred[(y * width + x) * channels + channel] = clampCpuByte(sum);
                }

                if (channels == 4) {
                    blurred[(y * width + x) * channels + 3] = image[(y * width + x) * channels + 3];
                }
            }
        }

        for (y = 0; y < height; ++y) {
            for (x = 0; x < width; ++x) {
                int base = (y * width + x) * channels;
                int channel;

                for (channel = 0; channel < 3; ++channel) {
                    float original_value = (float)image[base + channel];
                    float blurred_value = (float)blurred[base + channel];
                    float sharpened = original_value + SHARPEN_AMOUNT * (original_value - blurred_value);
                    output[base + channel] = clampCpuByte(sharpened);
                }

                if (channels == 4) {
                    output[base + 3] = image[base + 3];
                }
            }
        }

        free(blurred);
    } else {
        for (y = 0; y < height; ++y) {
            for (x = 0; x < width; ++x) {
                int left_x = x - 1;
                int right_x = x + 1;
                int top_y = y - 1;
                int bottom_y = y + 1;
                int channel;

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

                for (channel = 0; channel < 3; ++channel) {
                    float center = (float)image[(y * width + x) * channels + channel];
                    float left = (float)image[(y * width + left_x) * channels + channel];
                    float right = (float)image[(y * width + right_x) * channels + channel];
                    float top = (float)image[(top_y * width + x) * channels + channel];
                    float bottom = (float)image[(bottom_y * width + x) * channels + channel];
                    float value = 5.0f * center - left - right - top - bottom;

                    output[(y * width + x) * channels + channel] = clampCpuByte(value);
                }

                if (channels == 4) {
                    output[(y * width + x) * channels + 3] = image[(y * width + x) * channels + 3];
                }
            }
        }
    }

    printf("CPU image enhancement time: %.3f ms\n",
           ((double)(clock() - start_time) * 1000.0) / (double)CLOCKS_PER_SEC);
}
