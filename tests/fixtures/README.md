`crop_reference.npz` is generated with PyTorch 2.1.2 using
`torch.nn.functional.interpolate` (bilinear, `align_corners=False`), RNG seed 7.
Four boxes exercise clipping, rescaling, noninteger coordinates and nonpositive
width. The fixture contains no model weights or dataset images.

To regenerate it in a separate environment with NumPy and PyTorch installed, run
`python tests/fixtures/generate_crop_reference.py` from the repository root.
The Jittor regression tests read the committed fixture and do not require PyTorch.
