'''
Build the lung phantom of the paper from the CT volume of subject Lung_Dx-B0036 of the Lung-PET-CT-Dx
collection (The Cancer Imaging Archive).

    python make_lung.py DICOM_FOLDER OUT_FOLDER [--seed 42] [--noise 0.005] [--width 768]

DICOM_FOLDER is the subject's folder (Lung_Dx-B0036, with the .dcm files two levels below it). Parallel-beam
projections of 350 x 768 pixels are computed at 360 angles from 0 to pi and scaled to [0, 1]. The slices of 512 x 512
pixels are padded with zeros to --width first, so that the object stays in the field of view. Each projection is then displaced
horizontally and vertically by amounts drawn uniformly from -20 to 20 pixels (--seed selects the displacement set, 42
to 47 in the paper), and Gaussian noise of standard deviation --noise is added (0.005, 0.01 and 0.015 in the paper).
Writes projections.npy, thetas.npy, true_dx.npy and true_dy.npy.
'''
import argparse, os
from glob import glob

import numpy as np
import torch
from pydicom import dcmread
from torch_radon import Radon

from shake_correction import shift_projections

def clean_projections(dicom_folder, width=768):
    filenames = sorted(glob(os.path.join(dicom_folder, '*', '*', '*.dcm')))
    if len(filenames) == 0:
        raise FileNotFoundError(f'no .dcm files two levels below {dicom_folder}')
    pad = (width - 512) // 2
    volume = np.zeros((len(filenames), width, width), dtype=np.int16)
    for i, fn in enumerate(filenames):
        volume[i, pad:pad + 512, pad:pad + 512] = dcmread(fn).pixel_array

    thetas = np.linspace(0, np.pi, 360, True)
    projections = np.zeros((len(thetas), volume.shape[0], width), dtype=np.float32)
    radon = Radon(width, thetas, clip_to_circle=False)
    for i, v in enumerate(volume):
        v = torch.from_numpy(v.astype(np.float32)).reshape(1, width, width).cuda()
        projections[:, i] = radon.forward(v).cpu().numpy()[0]

    projections = projections.astype(np.float32) - projections.min()
    projections /= projections.max()
    return projections, thetas

def displace(projections, seed, noise=0.0):
    '''Displace every projection by uniform random amounts on both axes, then add Gaussian noise'''
    np.random.seed(seed)
    true_dx = np.random.uniform(-20, 20, size=projections.shape[0]).astype(np.float32)
    true_dy = np.random.uniform(-20, 20, size=projections.shape[0]).astype(np.float32)
    projections = shift_projections(projections, true_dx, true_dy)
    if noise > 0: # detector noise: added after the displacement
        rng = np.random.default_rng(100000 + seed)
        projections = projections + rng.normal(0, noise, projections.shape).astype(np.float32)
    return projections, true_dx, true_dy

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dicom_folder')
    ap.add_argument('out')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--noise', type=float, default=0.0)
    ap.add_argument('--width', type=int, default=768, help='detector width in pixels, 512 for the unpadded slices')
    args = ap.parse_args()
    if args.width < 512 or args.width % 2: ap.error('--width has to be even and at least 512')

    projections, thetas = clean_projections(args.dicom_folder, args.width)
    projections, true_dx, true_dy = displace(projections, args.seed, args.noise)

    os.makedirs(args.out, exist_ok=True)
    for name, value in (('projections', projections), ('thetas', thetas), ('true_dx', true_dx), ('true_dy', true_dy)):
        np.save(os.path.join(args.out, name + '.npy'), value)
    print('saved', args.out, projections.shape)
