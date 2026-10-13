'''
Check of the installation on a small synthetic object, with no data needed.

    python demo.py [--constrained]

Spheres are projected at 180 angles, every projection is displaced by up to 8 pixels on both axes, and the three
steps are run. Prints the displacement error after each step and writes the slice before and after to demo_out/.
'''
import argparse, os

import cv2 as cv
import numpy as np
import torch
from torch_radon import Radon

import datasets
import shake_correction
from run import shift_errors, to8

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--constrained', action='store_true', help='horizontal step with the normalized loss and the pinned object position')
args = ap.parse_args()

device = torch.device('cuda')
rng = np.random.default_rng(0)
size, n_slices, n_angles = 256, 128, 180
thetas = np.linspace(0, np.pi, n_angles, endpoint=False)

# one large sphere filled with small ones
zz, yy, xx = np.mgrid[:n_slices, :size, :size].astype(np.float32)
volume = 0.3 * ((xx - 128) ** 2 + (yy - 128) ** 2 + (zz - 64) ** 2 < 80 ** 2)
for _ in range(300):
    cz, cy, cx = rng.uniform(4, n_slices - 4), rng.uniform(68, 188), rng.uniform(68, 188)
    r = rng.uniform(2, 7)
    volume[(xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2 < r ** 2] += rng.uniform(0.3, 1.0)
volume = volume.astype(np.float32)

radon = Radon(size, thetas, clip_to_circle=False)
sinograms = radon.forward(torch.from_numpy(volume).to(device)).cpu().numpy()  # (n_slices, n_angles, size)
clean = np.ascontiguousarray(sinograms.transpose(1, 0, 2))                    # (n_angles, n_slices, size)
clean = (clean - clean.min()) / (clean.max() - clean.min())

true_dx = rng.uniform(-8, 8, n_angles).astype(np.float32)
true_dy = rng.uniform(-8, 8, n_angles).astype(np.float32)
projections = shake_correction.shift_projections(clean, true_dx, true_dy)

z_index = n_slices // 2
result = shake_correction.correct(projections, thetas, z_index, datasets.scales((32, 8, 2), 1.0, n_iters=500), sigma=2,
                                  naive_params=dict(method='SIFT', steps=2), constrained=args.constrained, vertical=True,
                                  device=device)

zeros = np.zeros(n_angles)
states = (('uncorrected', zeros, zeros), ('naive stabilization', result['naive_dx'], result['naive_dy']),
          ('horizontal step', result['dx'], result['naive_dy']), ('both steps', result['dx'], result['dy']))
os.makedirs('demo_out', exist_ok=True)
for label, dx, dy in states:
    ex, ey = shift_errors(dx, dy, true_dx, true_dy, thetas)
    print(f'{label:20s} horizontal {ex:6.2f} px, vertical {ey:6.2f} px')
    recon = shake_correction.reconstruct(projections, thetas, dx, dy, z_index)[0]
    cv.imwrite(os.path.join('demo_out', label.replace(' ', '_') + '.png'), to8(recon))
