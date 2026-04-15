#ifndef BLUR_DETECTION_CUH
#define BLUR_DETECTION_CUH

#ifdef __cplusplus
extern "C" {
#endif

#define BLUR_THRESHOLD 100.0f
#define TILE_SIZE 16

float detectBlur(unsigned char* h_image, int width, int height, int channels);
void setBlurThreshold(float threshold);
float getBlurThreshold(void);

#ifdef __cplusplus
}
#endif

#endif
