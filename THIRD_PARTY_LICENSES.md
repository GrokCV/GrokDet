# Third-Party Licenses and Notices

GrokDet contains both original work and software derived from third-party
projects. The root `LICENSE` applies to GrokDet's original contributions and
to Apache-2.0-licensed derived material, subject to preservation of upstream
notices. It does not replace license terms that apply to third-party files.

## OpenMMLab projects

The following upstream projects are licensed under the Apache License 2.0:

| Project | Upstream source | Main local scope |
| --- | --- | --- |
| MMDetection | https://github.com/open-mmlab/mmdetection | `models/`, `datasets/`, `evaluation/`, `structures/`, `configs/`, and related utilities |
| MMCV | https://github.com/open-mmlab/mmcv | `mmcv/` and related build integration |
| MMEngine | https://github.com/open-mmlab/mmengine | `mmengine/` and related runtime integration |

GrokDet contains substantial modifications to this material, including
changes to registration, component construction, imports, runtime integration,
and project organization. Original copyright and attribution notices remain
applicable. The complete Apache License 2.0 text is provided in the root
`LICENSE` file.

The vendored and modified source was based on the following upstream
revisions:

| Project | Upstream revision | Version / snapshot note |
| --- | --- | --- |
| MMDetection | [`cfd5d3a`](https://github.com/open-mmlab/mmdetection/commit/cfd5d3a) | Latest `main` snapshot used by GrokDet (2024-02-05) |
| MMCV | [`a8073c7`](https://github.com/open-mmlab/mmcv/commit/a8073c7) | Latest `main` snapshot used by GrokDet (2026-01-16); local package version is `2.2.0` |
| MMEngine | [`508cb32`](https://github.com/open-mmlab/mmengine/commit/508cb32) | Version `0.11.0rc2` (2025-12-23) |

## MMCV operations with separate NVIDIA terms

MMCV identifies several operations as exceptions to its general Apache-2.0
license. The following files are present in GrokDet and remain governed by
their respective NVIDIA notices and license terms; they are **not** relicensed
under Apache-2.0 by GrokDet:

- `mmcv/ops/csrc/pytorch/cuda/upfirdn2d_kernel.cu`
- `mmcv/ops/csrc/pytorch/cuda/fused_bias_leakyrelu_cuda.cu`
- `mmcv/ops/csrc/pytorch/cuda/bias_act_cuda.cu`
- `mmcv/ops/csrc/pytorch/cuda/filtered_lrelu.cu`
- `mmcv/ops/conv2d_gradfix.py`

The copyright and license notices embedded in those files must be retained.
In particular, `fused_bias_leakyrelu_cuda.cu` identifies the NVIDIA Source
Code License-NC. Other listed files contain restrictive NVIDIA notices. Users
and redistributors are responsible for ensuring that their intended use and
distribution comply with the applicable terms.

MMCV's upstream exception list is available at:
https://github.com/open-mmlab/mmcv/blob/main/LICENSES.md

## Other file-level attributions

Some source files contain notices or provenance references for additional
projects and contributors, including PyTorch, Detectron2/fvcore, GLIP, YOLOX,
ubelt, NVIDIA, Microsoft, Facebook/Meta, Western Digital, Cambricon, Huawei,
SenseTime, and others. Those file-level copyright, provenance, and license
notices must be retained. Inclusion here does not imply that every referenced
project's code is redistributed, nor does a reference alone change the license
of the surrounding file.

## Data, model weights, and external assets

The GrokDet software license does not automatically apply to datasets,
annotations, pretrained model weights, downloaded images, fonts, or other
external assets. Each such artifact remains subject to its own terms. Users
must review those terms before use or redistribution.

## Scope note

This document is an attribution and license inventory, not legal advice. If a
file conflicts with this summary, the copyright and license notice supplied
with that file controls.
