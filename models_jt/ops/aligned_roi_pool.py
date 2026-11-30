"""Aligned adaptive 7x7 RoIAlign with gradients for the input features."""

import jittor as jt


_SAMPLE = r"""
template<bool backward>
GROK_ROI_INLINE float grok_roi_bin(float* feature, const float* box, int channels,
                                  int height, int width, int index, float incoming) {
    const int px = index % 7;
    const int py = index / 7 % 7;
    const int channel = index / 49 % channels;
    const float* roi = box + 4 * (index / (49 * channels));
    const float start_x = roi[0] - 0.5f, start_y = roi[1] - 0.5f;
    const float bin_w = ((roi[2] - 0.5f) - start_x) / 7.f;
    const float bin_h = ((roi[3] - 0.5f) - start_y) / 7.f;
    const int nx = int(ceilf(bin_w)), ny = int(ceilf(bin_h));
    float* pixels = feature + height * width * channel;
    float sum = 0;
    for (int iy = 0; iy < ny; ++iy) {
        float y = start_y + py * bin_h + (iy + 0.5f) * bin_h / ny;
        if (y < -1.f || y > height) continue;
        y = fminf(fmaxf(y, 0.f), float(height - 1));
        int y0 = int(y), y1 = y0 < height - 1 ? y0 + 1 : y0;
        float dy = y - y0;
        for (int ix = 0; ix < nx; ++ix) {
            float x = start_x + px * bin_w + (ix + 0.5f) * bin_w / nx;
            if (x < -1.f || x > width) continue;
            x = fminf(fmaxf(x, 0.f), float(width - 1));
            int x0 = int(x), x1 = x0 < width - 1 ? x0 + 1 : x0;
            float dx = x - x0;
            if (backward) {
                float grad = incoming / (nx * ny);
                GROK_ROI_ADD(pixels + y0 * width + x0, grad * (1.f - dx) * (1.f - dy));
                GROK_ROI_ADD(pixels + y0 * width + x1, grad * dx * (1.f - dy));
                GROK_ROI_ADD(pixels + y1 * width + x0, grad * (1.f - dx) * dy);
                GROK_ROI_ADD(pixels + y1 * width + x1, grad * dx * dy);
            } else {
                sum += (1.f - dy) * ((1.f - dx) * pixels[y0 * width + x0] +
                                     dx * pixels[y0 * width + x1]) +
                       dy * ((1.f - dx) * pixels[y1 * width + x0] +
                             dx * pixels[y1 * width + x1]);
            }
        }
    }
    return nx && ny ? sum / (nx * ny) : 0.f;
}
"""

_CUDA_KERNEL = r"""
__global__ void grok_roi_kernel(@ARGS_DEF) {
    @PRECALC
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = out0_shape0 * out0_shape1 * 49;
    if (index < count)
        out0_p[index] = grok_roi_bin<false>(in0_p, in1_p, in0_shape1,
                                           in0_shape2, in0_shape3, index, 0.f);
}
int count = out0_shape0 * out0_shape1 * 49;
grok_roi_kernel<<<(count + 255) / 256, 256>>>(@ARGS);
"""

_CUDA_BACKWARD = r"""
__global__ void grok_roi_backward(@ARGS_DEF) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < in2_shape0 * in2_shape1 * 49)
        grok_roi_bin<true>(out0_p, in1_p, out0_shape1, out0_shape2,
                           out0_shape3, index, in2_p[index]);
}
cudaMemsetAsync(out0_p, 0, out0_shape1 * out0_shape2 * out0_shape3 * sizeof(float));
int count = in2_shape0 * in2_shape1 * 49;
grok_roi_backward<<<(count + 255) / 256, 256>>>(@ARGS);
"""


def roi_align(feature, boxes):
    """Pool K boxes expressed in feature-map coordinates into K,C,7,7."""
    if feature.shape[0] != 1 or feature.dtype != 'float32':
        raise ValueError('RoIAlign expects one FP32 feature map')
    return jt.code(
        (boxes.shape[0], feature.shape[1], 7, 7), 'float32', [feature, boxes],
        cpu_header=('#include <cmath>\n#include <cstring>\n#define GROK_ROI_INLINE inline\n'
                    '#define GROK_ROI_ADD(p,v) (*(p) += (v))\n' + _SAMPLE),
        cpu_src="""
        for (int i = 0; i < out0_shape0 * out0_shape1 * 49; ++i)
            out0_p[i] = grok_roi_bin<false>(in0_p, in1_p, in0_shape1,
                                           in0_shape2, in0_shape3, i, 0.f);
        """,
        cpu_grad_src=["""
        memset(out0_p, 0, out0_shape1 * out0_shape2 * out0_shape3 * sizeof(float));
        for (int i = 0; i < in2_shape0 * in2_shape1 * 49; ++i)
            grok_roi_bin<true>(out0_p, in1_p, out0_shape1, out0_shape2,
                               out0_shape3, i, in2_p[i]);
        """],
        cuda_header=('#define GROK_ROI_INLINE __device__ inline\n'
                     '#define GROK_ROI_ADD(p,v) atomicAdd(p,v)\n' + _SAMPLE),
        cuda_src=_CUDA_KERNEL, cuda_grad_src=[_CUDA_BACKWARD])
