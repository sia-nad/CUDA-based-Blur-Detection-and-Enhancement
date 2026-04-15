# CUDA Blur Detection & Automatic Image Enhancement

This project implements a complete C-style CUDA pipeline for blur detection and automatic image enhancement using `stb_image` and `stb_image_write` for image I/O. It includes GPU and CPU reference implementations, timing utilities, PSNR reporting, and result image export.

## Project Layout

```text
cuda_blur_project/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── blur_detection.cuh
│   ├── image_enhancement.cuh
│   ├── utils.cuh
│   ├── stb_image.h
│   └── stb_image_write.h
├── src/
│   ├── main.cu
│   ├── blur_detection.cu
│   ├── image_enhancement.cu
│   └── utils.cu
├── cpu_reference/
│   ├── cpu_blur_detection.c
│   └── cpu_image_enhancement.c
└── results/
```

## Features

- GPU grayscale conversion
- GPU Laplacian-based blur detection with shared-memory tiling
- Parallel two-pass reduction for mean and variance
- Gaussian blur in constant memory for unsharp masking
- High-pass sharpening kernel
- CPU reference implementations for comparison
- GPU timing with `cudaEvent_t`
- CPU timing with `clock()`
- PSNR computation between original and enhanced outputs

## Build

```bash
cmake -S . -B build
cmake --build build --config Release
```

## Run

```bash
./build/cuda_blur <image_path> [--method 0|1] [--threshold 100]
```

On Windows with a multi-config generator:

```bash
.\build\Release\cuda_blur.exe <image_path> [--method 0|1] [--threshold 100]
```

## Arguments

- `image_path`: input image file path
- `--method 0`: unsharp masking
- `--method 1`: high-pass sharpening
- `--threshold value`: blur classification threshold

## Output

- `results/gpu_enhanced.png`
- `results/cpu_enhanced.png`
- `results/timing_log.txt`
- console timing table and speedup factor
- console blur variance and PSNR output

## Notes

- Images with 3 or 4 channels are supported.
- Alpha is preserved when the input image has 4 channels.
- The default blur threshold is `100.0f`.
- The default sharpen amount is `1.5f`.
