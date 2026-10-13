'''
Settings of the paper for every data set, and readers for the file formats of the scans.

A setting is the arguments of shake_correction.correct():
    naive_params  keypoint detector of naive stabilization and its parameters (steps is k_max)
    z_index       detector row of the horizontal step
    gd_params     scales of the horizontal step, coarse to fine
    sigma         Gaussian width of the horizontal step in pixels
    vertical      whether the paper shows the scan with the vertical step
'''
import struct

import cv2 as cv
import numpy as np

def scales(scale_factors, circle_ratio, n_iters=1000, region_crop=None):
    gd_params = [dict(n_iters=n_iters, scale_factor=s, circle_ratio=circle_ratio) for s in scale_factors]
    if region_crop is not None:
        for params in gd_params:
            params['region_crop'] = region_crop
    return gd_params

def sift(contrastThreshold=0.04, nOctaveLayers=8, sigma=1.0, steps=2):
    return dict(method='SIFT', contrastThreshold=contrastThreshold, nOctaveLayers=nOctaveLayers, sigma=sigma, steps=steps)

ORB = dict(method='ORB', steps=2)

SETTINGS = {
    # synthetic data: 360 projections of 350 x 512 pixels, see make_lung.py
    'Lung': dict(naive_params=sift(0.005, 10, 0.8, steps=10), z_index=100, gd_params=scales((64, 32, 4), 1.0), sigma=2, vertical=True),
    # the same with added noise: a wider first blur of SIFT, which otherwise returns keypoints of the noise
    'LungNoisy': dict(naive_params=sift(0.005, 10, 2.4, steps=10), z_index=100, gd_params=scales((64, 32, 4), 1.0), sigma=2, vertical=True),

    # synchrotron scans of Cheng et al. 2014
    'HeLa1': dict(naive_params=ORB, z_index=430, gd_params=scales((64, 32, 16, 4, 2), 1.0), sigma=3, vertical=True),
    'HeLa2': dict(naive_params=ORB, z_index=500, gd_params=scales((64, 32, 16, 4, 2), 1.0), sigma=3, vertical=True),
    'A1': dict(naive_params=sift(), z_index=500, gd_params=scales((16, ), 0.8, n_iters=500), sigma=3, vertical=False),
    # the loss is restricted to a region of the slice, because air bubbles in the sample expand during the scan
    'A2': dict(naive_params=sift(), z_index=765, gd_params=scales((8, ), 1.0, n_iters=500, region_crop={'x': (300, 500), 'y': (300, 550)}), sigma=3, vertical=False),
    'A4': dict(naive_params=sift(sigma=1.6), z_index=510, gd_params=scales((64, 16, 4), 0.8), sigma=3, vertical=False),
    # naive stabilization fails on the last 22 projections of A6; the paper shows the first 267 (keep=267 in read_projections)
    'A6': dict(naive_params=sift(), z_index=500, gd_params=scales((64, 16, 4), 1.0), sigma=3, vertical=False),
    'A7': dict(naive_params=sift(), z_index=200, gd_params=scales((64, 16, 4), 1.0), sigma=3, vertical=False),
    'B2': dict(naive_params=sift(sigma=1.6), z_index=500, gd_params=scales((32, 8), 1.0), sigma=3, vertical=False),
}

def read_ipt_file(file_path):
    with open(file_path, 'rb') as file:
        # Read header
        magic_number, version, flags, x_size, y_size, z_size, t_size, \
        bytes_per_pixel, pixel_type, gray_levels = struct.unpack('<4sHH4IHHI', file.read(32))

        # Check if the magic number is correct
        if magic_number != b'.ipt':
            raise ValueError("Invalid IPT file format")

        # Check if the version is supported
        if version != 5:
            raise ValueError("Unsupported IPT file version")

        dtype = np.dtype(f'{"int" if pixel_type else "uint"}{bytes_per_pixel * 8}')

        file.seek(4096)
        slices = np.frombuffer(file.read(x_size * y_size * bytes_per_pixel * z_size), dtype=dtype).reshape((z_size, x_size, y_size))

    return slices / gray_levels

def read_projections(fn, background_fn=None, thetas_fn=None, keep=None):
    '''
    Projections as the method expects them: divided by the flat field where one is given, then scaled
    to [0, 1] over the whole scan (a .npy array is not rescaled). They are not converted to line integrals

    args:
        fn: .npy (n_angles, H, W), .txrm, .ipt, .ipt3 (uint16, 1024 x 1024) or a video of the projections
        background_fn: flat-field image, .xrm or .npy
        thetas_fn: .npy of the projection angles in radians. Without it they are read from the .txrm
                   metadata, or taken as steps of 1 degree
        keep: use the first `keep` projections only

    return:
        projections: (n_angles, H, W) float32, thetas: (n_angles, ) in radians
    '''
    thetas = None
    if fn.endswith('.npy'):
        projections = np.load(fn)
    elif fn.endswith('.txrm'):
        import xrmreader
        projections = xrmreader.read_txrm(fn)
        thetas = np.asarray(xrmreader.read_metadata(fn)['thetas'], dtype=np.float64)
    elif fn.endswith('.ipt3'):
        with open(fn, 'rb') as f:
            f.seek(2048)
            projections = np.frombuffer(f.read(), dtype=np.uint16).reshape(-1, 1024, 1024)
    elif fn.endswith('.ipt'):
        projections = read_ipt_file(fn)
    else:
        cap, frames = cv.VideoCapture(fn), []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))
        if len(frames) == 0:
            raise ValueError(f"cannot read projections from {fn}")
        projections = np.array(frames, dtype=np.float32)

    if thetas_fn is not None:
        thetas = np.load(thetas_fn).astype(np.float64)
    elif thetas is None:
        thetas = np.arange(projections.shape[0]) / 180 * np.pi

    if background_fn is not None:
        if background_fn.endswith('.npy'):
            background = np.load(background_fn)
        else:
            import xrmreader
            background = xrmreader.read_txrm(background_fn)
        if background.ndim > 2:
            background = background.mean(axis=0)
        background = cv.resize(background, (projections.shape[2], projections.shape[1]))
        projections = projections / background

    projections = projections.astype(np.float32)
    if not fn.endswith('.npy'): # arrays are taken as they are
        projections = (projections - projections.min()) / (projections.max() - projections.min())
    return projections[:keep], thetas[:keep]
