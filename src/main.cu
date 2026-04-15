#include "../include/blur_detection.cuh"
#include "../include/image_enhancement.cuh"
#include "../include/utils.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif
float cpuDetectBlur(unsigned char* image, int width, int height, int channels);
void cpuSetBlurThreshold(float threshold);
void cpuEnhanceImage(unsigned char* image, unsigned char* output,
                     int width, int height, int channels, int method);
#ifdef __cplusplus
}
#endif

static void printUsage(const char* program_name)
{
    printf("Usage: %s <image_path> [--method 0|1] [--threshold value]\n", program_name);
}

static void copyBuffer(unsigned char* dst, unsigned char* src, int total_bytes)
{
    int i;
    for (i = 0; i < total_bytes; ++i) {
        dst[i] = src[i];
    }
}

static void writeTimingLog(const char* path,
                           double cpu_blur_time, double cpu_enhance_time, double cpu_total_time,
                           float gpu_blur_time, float gpu_enhance_time, float gpu_total_time,
                           float gpu_variance, float cpu_variance)
{
    FILE* fp = fopen(path, "w");
    if (fp == NULL) {
        printf("Failed to write timing log: %s\n", path);
        return;
    }

    fprintf(fp, "GPU variance: %.6f\n", gpu_variance);
    fprintf(fp, "CPU variance: %.6f\n", cpu_variance);
    fprintf(fp, "+---------------------+--------------+--------------+\n");
    fprintf(fp, "| Operation           | CPU Time(ms) | GPU Time(ms) |\n");
    fprintf(fp, "+---------------------+--------------+--------------+\n");
    fprintf(fp, "| Blur Detection      | %12.3f | %12.3f |\n", cpu_blur_time, gpu_blur_time);
    fprintf(fp, "| Image Enhancement   | %12.3f | %12.3f |\n", cpu_enhance_time, gpu_enhance_time);
    fprintf(fp, "| Total               | %12.3f | %12.3f |\n", cpu_total_time, gpu_total_time);
    fprintf(fp, "+---------------------+--------------+--------------+\n");
    if (gpu_total_time > 0.0f) {
        fprintf(fp, "Speedup Factor: %.2fx\n", (float)(cpu_total_time / (double)gpu_total_time));
    } else {
        fprintf(fp, "Speedup Factor: N/A\n");
    }

    fclose(fp);
}

int main(int argc, char** argv)
{
    const char* image_path = NULL;
    int method = 0;
    float threshold = BLUR_THRESHOLD;
    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned char* h_image = NULL;
    unsigned char* h_output = NULL;
    unsigned char* h_cpu_output = NULL;
    int total_bytes = 0;
    float gpu_variance = 0.0f;
    float cpu_variance = 0.0f;
    float gpu_blur_time = 0.0f;
    float gpu_enhance_time = 0.0f;
    float gpu_total_time = 0.0f;
    double cpu_blur_time = 0.0;
    double cpu_enhance_time = 0.0;
    double cpu_total_time = 0.0;
    int gpu_blurred = 0;
    int cpu_blurred = 0;
    int i;

    if (argc < 2) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    image_path = argv[1];

    for (i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--method") == 0) {
            if (i + 1 >= argc) {
                printUsage(argv[0]);
                return EXIT_FAILURE;
            }
            method = atoi(argv[i + 1]);
            i += 1;
        } else if (strcmp(argv[i], "--threshold") == 0) {
            if (i + 1 >= argc) {
                printUsage(argv[0]);
                return EXIT_FAILURE;
            }
            threshold = (float)atof(argv[i + 1]);
            i += 1;
        } else {
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (method != 0 && method != 1) {
        printf("Invalid method: %d\n", method);
        return EXIT_FAILURE;
    }

    h_image = loadImage(image_path, &width, &height, &channels);
    if (h_image == NULL) {
        return EXIT_FAILURE;
    }

    if (channels < 3) {
        printf("Unsupported channel count: %d\n", channels);
        freeImage(h_image);
        return EXIT_FAILURE;
    }

    total_bytes = width * height * channels;
    h_output = (unsigned char*)malloc((size_t)total_bytes);
    h_cpu_output = (unsigned char*)malloc((size_t)total_bytes);

    if (h_output == NULL || h_cpu_output == NULL) {
        printf("Host output allocation failed\n");
        free(h_cpu_output);
        free(h_output);
        freeImage(h_image);
        return EXIT_FAILURE;
    }

    printf("Image: %s\n", image_path);
    printf("Width: %d\n", width);
    printf("Height: %d\n", height);
    printf("Channels: %d\n", channels);
    printf("Method: %d\n", method);
    printf("Threshold: %.3f\n", threshold);

    setBlurThreshold(threshold);
    cpuSetBlurThreshold(threshold);

    startTimer();
    gpu_variance = detectBlur(h_image, width, height, channels);
    gpu_blur_time = stopTimer();
    gpu_blurred = (gpu_variance < threshold) ? 1 : 0;
    gpu_total_time += gpu_blur_time;
    printf("GPU variance: %.6f\n", gpu_variance);
    printf("GPU blur detection time: %.3f ms\n", gpu_blur_time);

    if (gpu_blurred != 0) {
        startTimer();
        enhanceImage(h_image, h_output, width, height, channels, method);
        gpu_enhance_time = stopTimer();
        saveImage("results/gpu_enhanced.png", h_output, width, height, channels);
        printf("Saved GPU enhanced image to results/gpu_enhanced.png\n");
    } else {
        copyBuffer(h_output, h_image, total_bytes);
        printf("GPU enhancement skipped because the image is sharp\n");
    }
    gpu_total_time += gpu_enhance_time;
    if (gpu_enhance_time > 0.0f) {
        printf("GPU image enhancement time: %.3f ms\n", gpu_enhance_time);
    }

    computePSNR(h_image, h_output, total_bytes);

    startCpuTimer();
    cpu_variance = cpuDetectBlur(h_image, width, height, channels);
    cpu_blur_time = stopCpuTimer();
    cpu_blurred = (cpu_variance < threshold) ? 1 : 0;
    cpu_total_time += cpu_blur_time;
    printf("CPU variance: %.6f\n", cpu_variance);
    printf("CPU blur detection (wrapper) time: %.3f ms\n", cpu_blur_time);

    if (cpu_blurred != 0) {
        startCpuTimer();
        cpuEnhanceImage(h_image, h_cpu_output, width, height, channels, method);
        cpu_enhance_time = stopCpuTimer();
        saveImage("results/cpu_enhanced.png", h_cpu_output, width, height, channels);
        printf("Saved CPU enhanced image to results/cpu_enhanced.png\n");
    } else {
        copyBuffer(h_cpu_output, h_image, total_bytes);
        printf("CPU enhancement skipped because the image is sharp\n");
    }
    cpu_total_time += cpu_enhance_time;
    if (cpu_enhance_time > 0.0) {
        printf("CPU image enhancement (wrapper) time: %.3f ms\n", cpu_enhance_time);
    }

    printf("+---------------------+--------------+--------------+\n");
    printf("| Operation           | CPU Time(ms) | GPU Time(ms) |\n");
    printf("+---------------------+--------------+--------------+\n");
    printf("| Blur Detection      | %12.3f | %12.3f |\n", cpu_blur_time, gpu_blur_time);
    printf("| Image Enhancement   | %12.3f | %12.3f |\n", cpu_enhance_time, gpu_enhance_time);
    printf("| Total               | %12.3f | %12.3f |\n", cpu_total_time, gpu_total_time);
    printf("+---------------------+--------------+--------------+\n");

    if (gpu_total_time > 0.0f) {
        printf("Speedup Factor: %.2fx\n", (float)(cpu_total_time / (double)gpu_total_time));
    } else {
        printf("Speedup Factor: N/A\n");
    }

    writeTimingLog("results/timing_log.txt",
                   cpu_blur_time, cpu_enhance_time, cpu_total_time,
                   gpu_blur_time, gpu_enhance_time, gpu_total_time,
                   gpu_variance, cpu_variance);
    printf("Saved timing log to results/timing_log.txt\n");

    free(h_cpu_output);
    free(h_output);
    freeImage(h_image);

    return EXIT_SUCCESS;
}
