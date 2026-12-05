"""Native Jittor C++/CUDA RoIAlign supporting arbitrary output sizes and modes."""

import jittor as jt


_SAMPLE = r"""
template<bool backward, bool aligned, int sampling_ratio>
GROK_ROI_INLINE float grok_roi_bin(float* feature, const float* box, int channels,
                                  int height, int width, int out_h, int out_w,
                                  int index, float incoming) {
    const int bin_area = out_h * out_w;
    const int px = index % out_w;
    const int py = (index / out_w) % out_h;
    const int channel = (index / bin_area) % channels;
    const float* roi = box + 4 * (index / (bin_area * channels));
    const float offset = aligned ? 0.5f : 0.0f;
    const float start_x = roi[0] - offset;
    const float start_y = roi[1] - offset;
    float roi_w = (roi[2] - offset) - start_x;
    float roi_h = (roi[3] - offset) - start_y;
    if (!aligned) {
        roi_w = fmaxf(roi_w, 1.f);
        roi_h = fmaxf(roi_h, 1.f);
    }
    const float bin_w = roi_w / float(out_w);
    const float bin_h = roi_h / float(out_h);
    const int nx = sampling_ratio > 0 ? sampling_ratio : int(ceilf(bin_w));
    const int ny = sampling_ratio > 0 ? sampling_ratio : int(ceilf(bin_h));
    if (nx <= 0 || ny <= 0)
        return 0.f;
    float* pixels = feature + height * width * channel;
    float sum = 0.f;
    for (int iy = 0; iy < ny; ++iy) {
        float y = start_y + py * bin_h + (iy + 0.5f) * bin_h / float(ny);
        if (y < -1.f || y > height) continue;
        y = fminf(fmaxf(y, 0.f), float(height - 1));
        int y0 = int(y), y1 = y0 < height - 1 ? y0 + 1 : y0;
        float dy = y - y0;
        for (int ix = 0; ix < nx; ++ix) {
            float x = start_x + px * bin_w + (ix + 0.5f) * bin_w / float(nx);
            if (x < -1.f || x > width) continue;
            x = fminf(fmaxf(x, 0.f), float(width - 1));
            int x0 = int(x), x1 = x0 < width - 1 ? x0 + 1 : x0;
            float dx = x - x0;
            if (backward) {
                float grad = incoming / float(nx * ny);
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
    return sum / float(nx * ny);
}
"""

_CUDA_KERNEL = r"""
__global__ void grok_roi_kernel(@ARGS_DEF) {
    @PRECALC
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = out0_shape0 * out0_shape1 * out0_shape2 * out0_shape3;
    if (index < count)
        out0_p[index] = grok_roi_bin<false, GROK_ROI_ALIGNED, GROK_ROI_SAMPLING>(
            in0_p, in1_p, in0_shape1, in0_shape2, in0_shape3,
            out0_shape2, out0_shape3, index, 0.f);
}
int count = out0_shape0 * out0_shape1 * out0_shape2 * out0_shape3;
if (count > 0)
    grok_roi_kernel<<<(count + 255) / 256, 256>>>(@ARGS);
"""

_CUDA_BACKWARD = r"""
__global__ void grok_roi_backward(@ARGS_DEF) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = in2_shape0 * in2_shape1 * in2_shape2 * in2_shape3;
    if (index < count)
        grok_roi_bin<true, GROK_ROI_ALIGNED, GROK_ROI_SAMPLING>(
            out0_p, in1_p, out0_shape1, out0_shape2, out0_shape3,
            in2_shape2, in2_shape3, index, in2_p[index]);
}
cudaMemsetAsync(out0_p, 0,
                out0_shape0 * out0_shape1 * out0_shape2 * out0_shape3 * sizeof(float));
int count = in2_shape0 * in2_shape1 * in2_shape2 * in2_shape3;
if (count > 0)
    grok_roi_backward<<<(count + 255) / 256, 256>>>(@ARGS);
"""

_CPU_SRC = r"""
int count = out0_shape0 * out0_shape1 * out0_shape2 * out0_shape3;
for (int i = 0; i < count; ++i)
    out0_p[i] = grok_roi_bin<false, GROK_ROI_ALIGNED, GROK_ROI_SAMPLING>(
        in0_p, in1_p, in0_shape1, in0_shape2, in0_shape3,
        out0_shape2, out0_shape3, i, 0.f);
"""

_CPU_GRAD_SRC = r"""
memset(out0_p, 0,
       out0_shape0 * out0_shape1 * out0_shape2 * out0_shape3 * sizeof(float));
int count = in2_shape0 * in2_shape1 * in2_shape2 * in2_shape3;
for (int i = 0; i < count; ++i)
    grok_roi_bin<true, GROK_ROI_ALIGNED, GROK_ROI_SAMPLING>(
        out0_p, in1_p, out0_shape1, out0_shape2, out0_shape3,
        in2_shape2, in2_shape3, i, in2_p[i]);
"""


def roi_align(feature: jt.Var,
              boxes: jt.Var,
              output_size=7,
              spatial_scale: float = 1.0,
              sampling_ratio: int = 0,
              aligned: bool = True) -> jt.Var:
    """Pool K boxes into ``(K, C, out_h, out_w)`` using MMCV-compatible average RoIAlign.

    Args:
        feature (jt.Var): Single-image FP32 feature map of shape ``(1, C, H, W)``.
        boxes (jt.Var): Box coordinates of shape ``(K, 4)`` in ``xyxy`` format.
        output_size (int | tuple[int, int]): Output spatial size ``(H_out, W_out)``.
        spatial_scale (float): Scale factor applied to ``boxes`` before pooling.
        sampling_ratio (int): Samples per bin along each axis; ``<= 0`` uses adaptive
            ``ceil(bin_size)``.
        aligned (bool): If True, shift box coordinates by ``-0.5`` (MMCV default).
    """
    if isinstance(output_size, int):
        out_h = out_w = int(output_size)
    else:
        out_h, out_w = int(output_size[0]), int(output_size[1])
    if feature.shape[0] != 1:
        raise ValueError(f'RoIAlign expects a single-image feature map, got shape {feature.shape}')
    if feature.dtype != 'float32':
        feature = feature.float32()
    if boxes.shape[0] == 0:
        return jt.zeros((0, feature.shape[1], out_h, out_w), dtype='float32')
    if boxes.dtype != 'float32':
        boxes = boxes.float32()
    if spatial_scale != 1.0:
        boxes = boxes * float(spatial_scale)

    aligned_flag = 'true' if aligned else 'false'
    sampling_val = max(0, int(sampling_ratio))
    defines = (
        f'#define GROK_ROI_ALIGNED {aligned_flag}\n'
        f'#define GROK_ROI_SAMPLING {sampling_val}\n'
    )
    return jt.code(
        (boxes.shape[0], feature.shape[1], out_h, out_w), 'float32', [feature, boxes],
        cpu_header=(
            '#include <cmath>\n#include <cstring>\n'
            '#define GROK_ROI_INLINE inline\n'
            '#define GROK_ROI_ADD(p,v) (*(p) += (v))\n'
            + defines + _SAMPLE),
        cpu_src=_CPU_SRC,
        cpu_grad_src=[_CPU_GRAD_SRC],
        cuda_header=(
            '#define GROK_ROI_INLINE __device__ inline\n'
            '#define GROK_ROI_ADD(p,v) atomicAdd(p,v)\n'
            + defines + _SAMPLE),
        cuda_src=_CUDA_KERNEL,
        cuda_grad_src=[_CUDA_BACKWARD])
