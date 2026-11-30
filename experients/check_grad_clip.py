"""Check the optional memory-saving global L2 gradient clipping against Jittor."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['GROKDET_BACKEND'] = 'jittor'

import jittor as jt
from backends.jittor_backend import JtOptimWrapper


def run_case(max_norm, norm_type, strength, per_tensor):
    arrays = [np.arange(8, dtype=np.float32).reshape(2, 4) / 3.,
              np.array([1., -2.], dtype=np.float32),
              np.arange(3, dtype=np.float32).reshape(1, 3, 1),
              np.array([7.], dtype=np.float32)]
    params = [jt.array(a) for a in arrays]
    params[1].stop_grad()
    # Different learning rates exercise both groups in a normal optimizer step.
    groups = [dict(params=params[:2], lr=.25), dict(params=params[2:], lr=.5)]
    opt = jt.optim.SGD(groups, lr=.1, momentum=0.)
    clip = None if max_norm is None else dict(max_norm=max_norm, norm_type=norm_type)
    if clip is not None and per_tensor:
        clip['per_tensor'] = True
    wrapper = JtOptimWrapper(opt, clip_grad=clip)
    # The frozen parameter has a nonzero derivative in the mathematical loss.
    # The last trainable parameter is used with precisely zero gradient.
    loss = strength * ((params[0] * params[0]).sum() + params[1].sum() + params[2].sum()) + params[3].sum() * 0.
    wrapper.update_params(loss)
    result = [p.numpy().copy() for p in params]
    np.testing.assert_array_equal(result[1], arrays[1])
    np.testing.assert_array_equal(result[3], arrays[3])
    grad = np.concatenate((2. * arrays[0].ravel(), np.ones(arrays[2].size, dtype=np.float32))) * strength
    scale = 1. if max_norm is None else min(1., max_norm / (np.linalg.norm(grad, ord=norm_type) + 1e-6))
    np.testing.assert_allclose(result[0], arrays[0] - .25 * 2 * strength * arrays[0] * scale, atol=2e-6)
    np.testing.assert_allclose(result[2], arrays[2] - .5 * strength * scale, atol=2e-6)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    jt.flags.use_cuda = 0
    cases = {'clipped': (.15, 2., 1.), 'below_threshold': (100., 2., 1.),
             'zero_gradients': (.15, 2., 0.), 'zero_limit': (0., 2., 1.),
             'native_non_l2': (.15, 1., 1.), 'clipping_disabled': (None, 2., 1.)}
    errors = {}
    for name, cfg in cases.items():
        native = run_case(*cfg, per_tensor=False)
        small = run_case(*cfg, per_tensor=True)
        for a, b in zip(native, small):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=1e-6)
        errors[name] = max(float(np.abs(a - b).max()) for a, b in zip(native, small))
    result = dict(jittor_version=jt.__version__, device='cpu', max_abs_parameter_delta=errors)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
