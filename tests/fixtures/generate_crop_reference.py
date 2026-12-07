"""Generate an independent PyTorch oracle for Jittor bilinear crop regression."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    image = np.random.default_rng(7).normal(size=(1, 3, 33, 47)).astype(np.float32)
    boxes = np.array([[-7, -3, 18, 29], [7, 3, 41, 31],
                      [45, 30, 90, 80], [20, 10, 19, 12]], np.float32)
    scaled = torch.from_numpy(boxes.copy()) * torch.tensor([.7, .9, .7, .9])
    scaled[:, 0].clamp_(0, 46)
    scaled[:, 1].clamp_(0, 32)
    scaled[:, 2].clamp_(1, 47)
    scaled[:, 3].clamp_(1, 33)
    crops = []
    for box in scaled:
        x1, y1, x2, y2 = map(int, box)
        x2, y2 = max(x1 + 1, x2), max(y1 + 1, y2)
        crops.append(F.interpolate(torch.from_numpy(image)[:, :, y1:y2, x1:x2],
                                   size=(256, 128), mode='bilinear', align_corners=False))
    target = Path(__file__).with_name('crop_reference.npz')
    np.savez_compressed(target, image=image, boxes=boxes,
                        expected=torch.cat(crops).numpy())
    print(torch.__version__, 'crop fixture saved:', target)


if __name__ == '__main__':
    main()
