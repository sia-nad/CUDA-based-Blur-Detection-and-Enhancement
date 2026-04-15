#ifndef IMAGE_ENHANCEMENT_CUH
#define IMAGE_ENHANCEMENT_CUH

#ifdef __cplusplus
extern "C" {
#endif

#define SHARPEN_AMOUNT 1.5f

void enhanceImage(unsigned char* h_image, unsigned char* h_output,
                  int width, int height, int channels, int method);

#ifdef __cplusplus
}
#endif

#endif
