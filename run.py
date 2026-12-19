'''
Estimate the displacements of a scan and reconstruct it.

    python run.py PROJECTIONS --dataset A4 --background FLAT_FIELD.xrm --out out/A4 --reconstruct 510
    python run.py projections.npy --thetas thetas.npy --z-index 500 --scales 64 16 4 --sigma 3 --out out/scan

--dataset takes the settings of the paper for that data set (datasets.SETTINGS). Single options override them.
Writes naive_dx.npy, naive_dy.npy, gd_dx.npy, gd_dy.npy (the result of each step) and dx.npy, dy.npy (the totals:
shift_projections(projections, dx, dy) are the aligned projections) to --out, and the slices asked for with
--reconstruct as recon_<row>.npy and .png.
'''
import argparse, os, time

import cv2 as cv
import numpy as np
import torch

import datasets
import shake_correction

def translation_projector(thetas):
    '''Matrix that removes b cos(theta) + c sin(theta), the part of a horizontal shift that only translates the object'''
    A = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
    return np.eye(len(thetas)) - A @ np.linalg.pinv(A)

def shift_errors(dx, dy, true_dx, true_dy, thetas):
    '''
    Root-mean-square error in pixels of the total shifts dx, dy of correct(), for projections that were made
    with shift_projections(clean, true_dx, true_dy). The parts that do not change the reconstruction are removed:
    horizontally b cos(theta) + c sin(theta) (a constant is an error of the rotation axis and is kept),
    vertically the mean
    '''
    ex = translation_projector(thetas) @ (np.asarray(dx, dtype=np.float64) + true_dx)
    ey = np.asarray(dy, dtype=np.float64) + true_dy
    return float(np.sqrt(np.mean(ex ** 2))), float(np.sqrt(np.mean((ey - ey.mean()) ** 2)))

def to8(image):
    image = (image - image.min()) / (image.max() - image.min())
    return (image * 255).astype(np.uint8)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('projections', help='.npy (n_angles, H, W), .txrm, .ipt, .ipt3 or a video')
    ap.add_argument('--out', required=True, help='output folder')
    ap.add_argument('--dataset', choices=list(datasets.SETTINGS), help='use the settings of the paper for this data set')
    ap.add_argument('--thetas', help='.npy of the projection angles in radians')
    ap.add_argument('--background', help='flat-field image, .xrm or .npy')
    ap.add_argument('--keep', type=int, help='use the first KEEP projections only')
    ap.add_argument('--z-index', type=int, help='central detector row of both refinement steps')
    ap.add_argument('--row-offsets', type=int, nargs='+', default=shake_correction.ROW_OFFSETS, help='rows of the horizontal step relative to --z-index (default: -40 -20 0 20 40)')
    ap.add_argument('--scales', type=int, nargs='+', help='projections per parameter, coarse to fine')
    ap.add_argument('--iters', type=int, help='largest number of iterations per scale')
    ap.add_argument('--circle-ratio', type=float, help='mask radius as a fraction of half the slice width')
    ap.add_argument('--region', type=int, nargs=4, metavar=('X0', 'X1', 'Y0', 'Y1'), help='restrict the loss to this region of the slice')
    ap.add_argument('--sigma', type=float, help='Gaussian width of the horizontal step in pixels')
    ap.add_argument('--keypoints', choices=['SIFT', 'ORB'], help='keypoint detector of naive stabilization')
    ap.add_argument('--vertical', action=argparse.BooleanOptionalAction, default=True, help='run the vertical step')
    ap.add_argument('--normalize', action=argparse.BooleanOptionalAction, default=True, help='divide the total variation by the root-mean-square gradient')
    ap.add_argument('--pin', action=argparse.BooleanOptionalAction, default=True, help='keep the horizontal step from translating the object')
    ap.add_argument('--true-shifts', nargs=2, metavar=('DX', 'DY'), help='.npy files of the true displacements, to print the errors')
    ap.add_argument('--reconstruct', type=int, nargs='*', metavar='ROW', help='rows to reconstruct; without rows, the row --z-index')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    setting = dict(datasets.SETTINGS[args.dataset]) if args.dataset else dict(naive_params=dict(method='SIFT'), sigma=3)
    if args.z_index is not None: setting['z_index'] = args.z_index
    if args.sigma is not None: setting['sigma'] = args.sigma
    if args.keypoints is not None: setting['naive_params'] = dict(setting['naive_params'], method=args.keypoints)
    if args.scales is not None:
        # keep the mask and the iteration limit of --dataset, which are the same at all of its scales
        base = setting['gd_params'][0] if 'gd_params' in setting else dict(circle_ratio=1.0, n_iters=1000)
        setting['gd_params'] = [dict(base, scale_factor=s) for s in args.scales]
    if 'gd_params' not in setting or 'z_index' not in setting:
        ap.error('give --dataset, or both --z-index and --scales')
    setting['gd_params'] = [dict(params) for params in setting['gd_params']]
    for params in setting['gd_params']:
        if args.iters is not None: params['n_iters'] = args.iters
        if args.circle_ratio is not None: params['circle_ratio'] = args.circle_ratio
        if args.region is not None: params['region_crop'] = {'x': tuple(args.region[:2]), 'y': tuple(args.region[2:])}

    projections, thetas = datasets.read_projections(args.projections, args.background, args.thetas, args.keep)
    print(f'projections {projections.shape}, angles {np.degrees(thetas.min()):.1f} to {np.degrees(thetas.max()):.1f} degrees')
    print('settings', setting)

    t = time.time()
    result = shake_correction.correct(projections, thetas, row_offsets=args.row_offsets, normalize=args.normalize, pin=args.pin,
                                      vertical=args.vertical, verbose=args.verbose, device=torch.device('cuda'), **setting)
    print(f'displacements estimated in {time.time() - t:.1f} s')

    os.makedirs(args.out, exist_ok=True)
    for name, value in result.items():
        np.save(os.path.join(args.out, name + '.npy'), value)

    if args.true_shifts is not None:
        true_dx, true_dy = (np.load(fn) for fn in args.true_shifts)
        zeros = np.zeros(len(thetas))
        for label, dx, dy in (('uncorrected', zeros, zeros), ('naive stabilization', result['naive_dx'], result['naive_dy']),
                              ('horizontal step', result['dx'], result['naive_dy']), ('both steps', result['dx'], result['dy'])):
            ex, ey = shift_errors(dx, dy, true_dx, true_dy, thetas)
            print(f'{label:20s} horizontal {ex:6.2f} px, vertical {ey:6.2f} px')

    if args.reconstruct is not None:
        rows = args.reconstruct or [setting['z_index']]
        for row, recon in zip(rows, shake_correction.reconstruct(projections, thetas, result['dx'], result['dy'], rows)):
            np.save(os.path.join(args.out, f'recon_{row}.npy'), recon)
            cv.imwrite(os.path.join(args.out, f'recon_{row}.png'), to8(recon))
