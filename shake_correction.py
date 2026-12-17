'''
Vibration correction for parallel-beam tomography in three steps:

    1. naive stabilization      naive_stable, remove_translation
    2. horizontal displacement  x_gd_correction (the normalized total variation of temporary slices of five rows,
                                read from smoothed, upsampled filtered sinograms)
    3. vertical displacement    y_gd_correction (the normalized total variation of a temporary slab of five adjacent rows)

Steps 2 and 3 are optimized with Adam through the differentiable backprojection of torch-radon.

correct() runs the steps in order and reconstruct() applies the result. Conventions are in the README.
'''
import cv2 as cv

import numpy as np

import torch
from torch_radon import Radon

from tqdm import tqdm
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d

from cuda_recon import FBP

def rampfilter_torch(size, device=None, dtype=torch.float32):
    n1 = torch.arange(1, size // 2 + 1, 2, dtype=torch.int64, device=device)
    n2 = torch.arange(size // 2 - 1, 0, -2, dtype=torch.int64, device=device)
    n = torch.cat((n1, n2))
    f = torch.zeros(size, dtype=dtype, device=device)
    f[0] = 0.25
    f[1::2] = -1 / (torch.pi * n.to(dtype)) ** 2
    F = torch.fft.fft(f)
    return 2 * F.real

def apply_filter(sinogram, device=None):
    '''
    Ramp filter along the last axis, the filter of cuda_recon.FBP

    args:
        sinogram: (n_angles, width) or (N, n_angles, width) array

    return:
        filtered sinogram as a tensor of the same shape
    '''
    width = sinogram.shape[-1]
    sinogram = torch.tensor(sinogram, dtype=torch.float32).to(device)

    final_width = max(64, int(2 ** torch.ceil(torch.log2(torch.tensor(2 * (width * 1.5))))))
    left_pad_width = width // 4 + 1
    right_pad_width = final_width - width - left_pad_width

    # pad sinogram
    pad = (left_pad_width, right_pad_width)
    sinogram = torch.nn.functional.pad(sinogram, pad=(pad[0], pad[1]), mode='replicate')

    # apply filter
    ramp = rampfilter_torch(final_width, device=device)
    ramp = ramp.view(1, 1, -1) if sinogram.ndim == 3 else ramp.view(1, -1)
    sinogram_fft = torch.fft.fft(sinogram, dim=-1)
    sinogram = sinogram_fft * ramp
    sinogram = torch.fft.ifft(sinogram, dim=-1).real
    sinogram = sinogram[..., left_pad_width: left_pad_width + width]

    return sinogram

def remove_translation(dx, thetas):
    '''
    Remove the part A sin(theta + phase) = b cos(theta) + c sin(theta) of a horizontal shift curve,
    which only translates the object within the slice
    '''
    def sine_wave(theta, A, phase):
        return A * np.sin(theta + phase)

    # Fit the sine wave to naive_dx
    (A, phase), _ = curve_fit(sine_wave, thetas, dx, p0=[1, 0])

    # Generate the fitted sine wave
    fitted_sine_wave = sine_wave(thetas, A, phase)

    return dx - fitted_sine_wave

def shift_projections(projections, dx=None, dy=None):
    '''Move projection i by dx[i] pixels to the right and dy[i] pixels down; the edge value fills the uncovered border'''
    assert dx is not None or dy is not None, "either dx or dy must be specified"
    if dx is None: dx = np.zeros_like(dy)
    if dy is None: dy = np.zeros_like(dx)

    stabilized = list()
    for dxi, dyi, p in zip(dx, dy, projections):
        M = np.float32([[1, 0, dxi], [0, 1, dyi]])
        stabilized.append(cv.warpAffine(p, M, (p.shape[1], p.shape[0]), borderMode=cv.BORDER_REPLICATE))

    return np.array(stabilized)

def calculate_keypoints(projections, contrastThreshold=0.04, nOctaveLayers=8, sigma=1.0, method='SIFT'):
    keypoints = list()
    descriptors = list()

    if method == 'SIFT':
        detector = cv.SIFT_create(contrastThreshold=contrastThreshold,
                                nOctaveLayers=nOctaveLayers, sigma=sigma)
    elif method == 'ORB':
        detector = cv.ORB_create()
    else:
        raise ValueError(f"unknown keypoint method {method}")

    for p in tqdm(projections, desc='Calculating keypoints'):
        p = (p - p.min()) / (p.max() - p.min())
        p = (p * 255).astype(np.uint8)
        k, d = detector.detectAndCompute(p, None)
        keypoints.append(k)
        descriptors.append(d)

    return keypoints, descriptors

def find_outlier(from_, to):
    _, inliers = cv.estimateAffinePartial2D(from_, to, method=cv.RANSAC)
    return inliers == 0

def naive_stable(projections, steps=2, match_ratio=0.4, contrastThreshold=0.04, nOctaveLayers=8, sigma=1.0, method='SIFT'):
    '''
    Rough shift of every projection from keypoints matched between projection i and i-k, k = 1 .. steps

    args:
        projections: (n_angles, H, W) array of projections
        steps: largest frame interval matched
        contrastThreshold, nOctaveLayers, sigma: SIFT parameters, unused with ORB
        method: 'SIFT' or 'ORB'

    return:
        dx, dy: (n_angles, ) shifts in pixels that stabilize the projections with shift_projections
    '''
    def calculate_shift(p1, desc1, p2, desc2):
        # too few keypoints to match
        if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
            return None, None

        if method == 'SIFT':
            matcher = cv.DescriptorMatcher_create(cv.DescriptorMatcher_FLANNBASED)
            knn_matches = matcher.knnMatch(desc1, desc2, 2)
            match = [m for m, n in knn_matches if m.distance < match_ratio * n.distance]
        elif method == 'ORB':
            matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
            match = matcher.match(desc1, desc2)
            match = sorted(match, key=lambda x: x.distance)

        if len(match) == 0:
            return None, None

        from_ = np.array([p1[m.queryIdx].pt for m in match])
        to = np.array([p2[m.trainIdx].pt for m in match])

        outliers = find_outlier(from_, to)
        if all(outliers):
            return None, None

        y_diff = [p1[m.queryIdx].pt[1] - p2[m.trainIdx].pt[1] for m in match]
        x_diff = [p1[m.queryIdx].pt[0] - p2[m.trainIdx].pt[0] for m in match]

        x_diff = np.array([x for x, outlier in zip(x_diff, outliers) if not outlier])
        y_diff = np.array([y for y, outlier in zip(y_diff, outliers) if not outlier])

        return np.mean(x_diff), np.mean(y_diff)

    def calculate_final_shifts(diffs, valid_mask, steps, n_frames):
        # the shift of frame i is the weighted mean of (shift of frame i-k) + (offset between i-k and i) over the
        # matched intervals k = 1 .. steps, with weight exp(-(k - 1) / 2), so that near neighbors count most
        final_shifts = np.zeros(n_frames)

        # Iterate over each frame
        for i in range(n_frames):
            # Accumulate contributions from all valid previous shifts
            total_shift = 0
            total_weight = 0
            for step in range(steps):
                prev_frame = i - (step + 1)  # Calculate the previous frame index
                if prev_frame >= 0 and valid_mask[step, i]:  # Check bounds and validity
                    weight = np.exp(-step * 0.5)  # Exponential weight
                    total_shift += (diffs[step, i] + final_shifts[prev_frame]) * weight
                    total_weight += weight

            # Compute the average if there are valid contributions
            if total_weight > 0:
                final_shifts[i] = total_shift / total_weight

        return final_shifts

    n_angles = projections.shape[0]

    y_diffs = np.zeros((steps, n_angles))
    x_diffs = np.zeros((steps, n_angles))
    valid_mask = np.zeros((steps, n_angles), dtype=bool)
    keypoints, descriptors = calculate_keypoints(projections, contrastThreshold, nOctaveLayers, sigma, method)

    for step in tqdm(range(1, steps+1), desc='Naive Correction - Step', position=0):
        for i in tqdm(range(step, n_angles), desc='Naive Correction', position=1, leave=False):
            x_diff, y_diff = calculate_shift(keypoints[i-step], descriptors[i-step], keypoints[i], descriptors[i])

            if x_diff is not None:
                valid_mask[step-1, i] = True
                x_diffs[step-1, i], y_diffs[step-1, i] = x_diff, y_diff

    n_unmatched = int((~valid_mask[0, 1:]).sum())
    if n_unmatched > 0:
        print(f"Warning: {n_unmatched} of {n_angles - 1} projections could not be matched with their predecessor")

    final_dx = calculate_final_shifts(x_diffs, valid_mask, steps, n_angles)
    # the vertical shift uses the nearest neighbor only
    final_dy = calculate_final_shifts(y_diffs, valid_mask, 1, n_angles)
    return final_dx, final_dy

def smooth_upsample_sinogram(filtered_sinogram, sigma=2, upsample=4):
    '''
    Gaussian blur along the detector, then band-limited resampling on a grid `upsample` times finer

    args:
        filtered_sinogram: (n_angles, width) tensor
        sigma: standard deviation of the blur in pixels, 0 for none

    return:
        (n_angles, upsample * (width - 1) + 1) tensor
    '''
    n_angles, width = filtered_sinogram.shape
    device = filtered_sinogram.device

    if sigma > 0:
        radius = int(np.ceil(4 * sigma))
        x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-x**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        padded = torch.nn.functional.pad(filtered_sinogram[:, None, :], (radius, radius), mode='replicate')
        filtered_sinogram = torch.nn.functional.conv1d(padded, kernel[None, None, :])[:, 0]

    # extend each row with a ramp from its last value back to its first, so the periodic signal is continuous
    n_fft = 2 * 2 ** int(np.ceil(np.log2(width)))
    t = torch.linspace(0, 1, n_fft - width + 2, device=device)[1:-1]
    extended = torch.cat([filtered_sinogram, filtered_sinogram[:, -1:] * (1 - t) + filtered_sinogram[:, :1] * t], dim=1)

    # zero-pad the spectrum
    F = torch.fft.rfft(extended, dim=1)
    F_up = torch.zeros(n_angles, upsample * n_fft // 2 + 1, dtype=F.dtype, device=device)
    F_up[:, :F.shape[1]] = F
    F_up[:, F.shape[1] - 1] *= 0.5 # the old Nyquist bin is shared by +/- frequencies
    return (torch.fft.irfft(F_up, n=upsample * n_fft, dim=1) * upsample)[:, :upsample * (width - 1) + 1]

def sobel_kernel(device=None):
    '''Horizontal Sobel kernel; its transpose gives the vertical one'''
    kernel = torch.tensor(np.array([[1, 0, -1],
                                          [2, 0, -2],
                                          [1, 0, -1],]), dtype=torch.float32)
    return kernel.reshape(1, 1, 3, 3).to(device)

def loss_mask(size, circle_ratio, region_crop=None, device=None):
    '''
    Circle of radius circle_ratio (as a fraction of half the slice width), optionally cut to a rectangle

    args:
        region_crop: {'x': (start, end), 'y': (start, end)} in pixels of the slice
    '''
    mask = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    mask = np.sqrt(mask[0]**2 + mask[1]**2) <= circle_ratio
    mask = torch.tensor(mask, dtype=torch.float32, device=device)

    if region_crop is not None:
        x_start, x_end = region_crop['x']
        y_start, y_end = region_crop['y']
        region_mask = torch.zeros((size, size), dtype=torch.float32, device=device)
        region_mask[y_start:y_end, x_start:x_end] = 1.0
        mask = mask * region_mask

    return mask

def total_variation(X, kernel, normalize=True):
    '''
    Mean gradient magnitude of X (the caller multiplies X by the mask of loss_mask first).
    With normalize it is divided by the root-mean-square gradient, so it does not fall when the image empties

    args:
        X: a slice (H, H), or a slab (n_rows, H, H) of adjacent rows. A slab adds the difference between neighboring
           rows to the gradient, scaled to the gain of the Sobel kernel (8)
    '''
    slab = X if X.ndim == 3 else X[None]
    x_grad = torch.nn.functional.conv2d(slab[:, None], kernel, padding='valid')[:, 0]
    y_grad = torch.nn.functional.conv2d(slab[:, None], torch.transpose(kernel, 2, 3), padding='valid')[:, 0]
    squared = x_grad**2 + y_grad**2
    if len(slab) > 1: # forward difference between adjacent rows, so a slab of n rows gives n - 1 gradient images
        squared = squared[:-1] + (8 * (slab[1:] - slab[:-1])[:, 1:-1, 1:-1])**2
    loss = torch.mean((squared + 1e-8) ** 0.5)
    if normalize:
        loss = loss / (torch.sqrt(torch.mean(squared)) + 1e-8)
    return loss

def x_gd_correction(sinograms, thetas, prev_dx=None, n_iters=500, scale_factor=16, patience=60, circle_ratio=0.8, region_crop=None, sigma=2, upsample=4, lr=1e-3, normalize=True, pin=True, verbose=False, device=None):
    '''
    One scale of the horizontal step. All rows share one shift per projection, a linear interpolation of
    n_angles // scale_factor free values (the control points). The filtered sinogram of every row is
    blurred along the detector, upsampled band-limited and read with linear interpolation at the shifted positions.
    The loss is the mean over the rows of the total variation of their slices

    args:
        sinograms: (n_rows, n_angles, width) naively stabilized sinograms, not filtered. One row may be given as (n_angles, width)
        thetas: (n_angles, ) array of projection angles in radians
        prev_dx: (n_angles, ) result of the earlier scale in pixels, zeros if None
        scale_factor: projections per free parameter of the shift curve
        patience: stop after this many iterations without a lower loss
        circle_ratio, region_crop: the mask of the loss, see loss_mask
        sigma: standard deviation of the Gaussian blur along the detector in pixels
        upsample: factor of the fine grid
        normalize: divide the total variation of every slice by its root-mean-square gradient
        pin: remove b cos(theta) + c sin(theta) from the shift curve at every iteration, so the optimization
             cannot translate the object

    return:
        dx: (n_angles, ) shifts in pixels with the earlier scales included, in the center_offset sign of FBP.run
    '''
    # Inside this function the shift curve is in units of half the detector width, (width - 1) / 2 pixels, so that the
    # learning rate does not depend on the detector size. It is converted from and back to pixels at the ends.
    sinograms = np.asarray(sinograms, dtype=np.float32)
    if sinograms.ndim == 2: sinograms = sinograms[None]
    _, n_angles, width = sinograms.shape
    sobel = sobel_kernel(device)
    mask = loss_mask(width, circle_ratio, region_crop, device)

    if prev_dx is not None:
        prev_dx = torch.tensor(prev_dx, dtype=torch.float32, device=device) / (width - 1) * 2
    else:
        prev_dx = torch.zeros(n_angles, dtype=torch.float32, device=device)

    if pin: # least-squares projection that removes b cos(theta) + c sin(theta)
        B = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
        Q = torch.tensor(np.eye(n_angles) - B @ np.linalg.pinv(B), dtype=torch.float32, device=device) # removes the object translation

    # ramp filter, every row scaled on its own to zero mean and unit variance
    grids = list()
    for sinogram in sinograms:
        filtered = apply_filter(sinogram, device)
        filtered = (filtered - filtered.mean()) / (filtered.std() + 1e-8)
        grids.append(smooth_upsample_sinogram(filtered, sigma, upsample)) # n_angles, upsample * (width - 1) + 1
    n_grid = grids[0].shape[1]

    shifts = torch.zeros((max(2, n_angles // scale_factor), ), dtype=torch.float32, requires_grad=True, device=device)
    pixels = torch.arange(width, dtype=torch.float32, device=device)

    radon = Radon(width, thetas, clip_to_circle=True)

    optimizer = torch.optim.Adam([shifts], lr=lr)

    best_loss = float('inf')
    best_shifts = None
    best_iter = n_iters

    for i in range(n_iters):
        optimizer.zero_grad()

        interpolated_shifts = torch.nn.functional.interpolate(shifts[None, None, ...], n_angles, mode='linear')[0, 0]
        interpolated_shifts = interpolated_shifts + prev_dx
        if pin:
            interpolated_shifts = Q @ interpolated_shifts

        # linear interpolation on the fine grid; the edge value is replicated outside the detector
        positions = (pixels[None, :] + interpolated_shifts[:, None] * (width - 1) / 2) * upsample
        positions = positions.clamp(0, n_grid - 1)
        left = positions.detach().floor().clamp(max=n_grid - 2).long()
        w = positions - left

        losses = list()
        for grid in grids:
            y = grid.gather(1, left) * (1 - w) + grid.gather(1, left + 1) * w
            X = torch.flip(radon.backward(y), [1]) * mask # flipped left-right, as in the runs of the paper
            losses.append(total_variation(X, sobel, normalize))
        loss = sum(losses) / len(losses)
        loss.backward()
        optimizer.step()

        if verbose and i % 10 == 0:
            print(f"Iteration {i+1}/{n_iters}, loss: {loss.item():.6f}")

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_shifts = interpolated_shifts.detach().clone()
            best_iter = i

        if i - best_iter > patience:
            if verbose: print(f"Early stopping at iteration {i+1}, no improvement for {patience} iterations.")
            break

    if best_shifts is None:
        raise FloatingPointError('the loss of the horizontal step is not finite')
    if verbose: print(f"Best shifts found at iteration {best_iter+1} with loss: {best_loss:.6f}")

    return best_shifts.cpu().numpy().astype(np.float64) * (width - 1) / 2  # (width - 1) / 2 px per unit, as the reading position uses

def y_gd_correction(sinogram, thetas, original_dy=None, gd_params=None, detector_sigma=2, lr=0.05, patience=60, circle_ratio=1.0, region_crop=None, upsample_z=4, slab=5, normalize=True, verbose=False, device=None):
    '''
    Vertical step. Adjacent rows are read at the shifted heights and backprojected into a slab, whose total variation is the loss

    args:
        sinogram: (n_band, n_angles, width) band of detector rows around the slice, horizontally corrected.
                  The band must cover the vertical error: (n_band-1)/2 has to exceed its largest value plus slab // 2
        thetas: (n_angles, ) array of projection angles in radians
        original_dy: (n_angles, ) starting vertical shift in rows, zeros if None
        gd_params: list of stages, run coarse to fine. Each has
                   scale_factor: angles per knot of the shift curve
                   sigma: Gaussian blur along the rows in pixels. Without blur the gradient only sees
                          the two neighboring rows; with blur the minimum is biased, so it ends at 0
                   n_iters: number of iterations
        detector_sigma: Gaussian blur along the detector in pixels, kept in every stage.
                        Without it the optimization does not move on noisy projections
        upsample_z: the filtered rows are resampled band-limited on a grid this many times finer along z
                    before the linear interpolation, as x_gd_correction does along the detector.
                    With 1 (plain linear interpolation between rows) noise pulls the shifts toward
                    half-integer rows, where two rows are averaged
        slab: number of adjacent rows reconstructed together (odd)
        normalize: divide the total variation of the slab by its root-mean-square gradient

    return:
        dy: (n_angles, ) vertical shift in rows, zero mean: angle i is read at row (n_band-1)/2 + dy[i]
    '''
    if gd_params is None:
        gd_params = [
            {'n_iters': 400, 'scale_factor': 64, 'sigma': 2},
            {'n_iters': 400, 'scale_factor': 32, 'sigma': 1},
            {'n_iters': 400, 'scale_factor': 16, 'sigma': 0},
        ]

    sinogram = np.asarray(sinogram, dtype=np.float32)
    n_band, n_angles, width = sinogram.shape
    center = (n_band - 1) / 2
    if slab < 1 or slab % 2 == 0: raise ValueError('slab has to be an odd number of rows')
    offsets = range(-(slab // 2), slab // 2 + 1)

    sobel = sobel_kernel(device)
    mask = loss_mask(width, circle_ratio, region_crop, device)

    radon = Radon(width, thetas, clip_to_circle=True)
    angle_index = torch.arange(n_angles, device=device)

    if original_dy is None:
        original_dy = np.zeros((n_angles, ))
    dy = np.asarray(original_dy, dtype=np.float32) * np.ones((n_angles, ), dtype=np.float32)
    # a constant only selects another slice, and the loss drifts to the smoothest one if it is left free
    dy = dy - dy.mean()

    for params in gd_params:
        sigma, scale_factor, n_iters = params.get('sigma', 0), params['scale_factor'], params['n_iters']

        rows = gaussian_filter1d(sinogram, sigma, axis=0) if sigma > 0 else sinogram
        if detector_sigma > 0:
            rows = gaussian_filter1d(rows, detector_sigma, axis=2)
        rows = apply_filter(rows, device) # ramp filter along the detector, (n_band, n_angles, width)
        if upsample_z > 1:
            fine = smooth_upsample_sinogram(rows.permute(1, 2, 0).reshape(n_angles * width, n_band), sigma=0, upsample=upsample_z)
            rows = fine.reshape(n_angles, width, -1).permute(2, 0, 1).contiguous() # (upsample_z * (n_band - 1) + 1, n_angles, width)
        n_rows = rows.shape[0]

        prev_dy = torch.tensor(dy, dtype=torch.float32, device=device)
        shifts = torch.zeros((max(2, n_angles // scale_factor), ), dtype=torch.float32, requires_grad=True, device=device)
        optimizer = torch.optim.Adam([shifts], lr=lr)

        best_loss = float('inf')
        best_dy = prev_dy
        best_iter = n_iters

        for i in range(n_iters):
            optimizer.zero_grad()

            interpolated_shifts = torch.nn.functional.interpolate(shifts[None, None, ...], n_angles, mode='linear')[0, 0]
            interpolated_shifts = interpolated_shifts - interpolated_shifts.mean() + prev_dy

            # linear interpolation between the two neighboring rows of the fine grid, per angle, for every row of the slab
            slices = list()
            for offset in offsets:
                z = ((interpolated_shifts + center + offset) * upsample_z).clamp(0, n_rows - 1)
                z0 = z.detach().floor().clamp(max=n_rows - 2).long()
                w = (z - z0)[:, None]
                y = rows[z0, angle_index] * (1 - w) + rows[z0 + 1, angle_index] * w
                slices.append(torch.flip(radon.backward(y), [1]) * mask) # flipped left-right, as in the runs of the paper

            loss = total_variation(torch.stack(slices), sobel, normalize)
            loss.backward()
            optimizer.step()

            if verbose and i % 10 == 0:
                print(f"Iteration {i+1}/{n_iters}, loss: {loss.item():.6f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_dy = interpolated_shifts.detach().clone()
                best_iter = i

            if i - best_iter > patience:
                if verbose: print(f"Early stopping at iteration {i+1}, no improvement for {patience} iterations.")
                break

        if verbose: print(f"Best shifts found at iteration {best_iter+1} with loss: {best_loss:.6f}")
        dy = best_dy.cpu().numpy()

    return dy

def rows_for_y(projections, dx, dy, z_index, k_rows=12):
    '''
    Rows z_index-k_rows .. z_index+k_rows of shift_projections(projections, dx, dy), as (2 * k_rows + 1, n_angles, width).
    Only a band of rows is warped, wide enough that no row of the result reads beyond it
    '''
    margin = int(np.ceil(np.abs(dy).max())) + 2
    lo, hi = max(z_index - k_rows - margin, 0), min(z_index + k_rows + margin + 1, projections.shape[1])
    band = shift_projections(projections[:, lo:hi], np.asarray(dx, np.float32), np.asarray(dy, np.float32))
    return np.ascontiguousarray(np.swapaxes(band[:, z_index - k_rows - lo:z_index + k_rows + 1 - lo], 0, 1))

# rows of the horizontal step, relative to z_index
ROW_OFFSETS = (-40, -20, 0, 20, 40)

def correct(projections, thetas, z_index, gd_params, sigma=3, naive_params=None, row_offsets=ROW_OFFSETS, normalize=True, pin=True, vertical=True, k_rows=12, verbose=False, device=None):
    '''
    The whole method on one scan

    args:
        projections: (n_angles, H, W) float32 array, scaled to [0, 1]
        thetas: (n_angles, ) array of projection angles in radians
        z_index: central detector row of the horizontal and the vertical step
        gd_params: list of scales of the horizontal step, run coarse to fine. Each is a dict of arguments of
                   x_gd_correction: n_iters, scale_factor, circle_ratio and optionally region_crop
        sigma: Gaussian width of the horizontal step in pixels
        naive_params: arguments of naive_stable
        row_offsets: rows of the horizontal step relative to z_index, which share one shift per projection
        normalize: divide the total variation by the root-mean-square gradient, in both steps
        pin: keep the horizontal step from translating the object
        vertical: run the vertical step
        k_rows: rows on each side of z_index that the vertical step reads

    return:
        dict with naive_dx, naive_dy, gd_dx, gd_dy (the result of each step) and the totals dx, dy:
        shift_projections(projections, dx, dy) are the aligned projections
    '''
    projections = np.asarray(projections, dtype=np.float32)
    x_rows = [z_index + offset for offset in row_offsets]
    if min(x_rows) < 0 or max(x_rows) >= projections.shape[1]:
        raise ValueError(f'rows {x_rows} of the horizontal step leave the detector ({projections.shape[1]} rows): change z_index or row_offsets')
    if vertical and not k_rows <= z_index < projections.shape[1] - k_rows:
        raise ValueError(f'the vertical step reads {k_rows} rows on each side of z_index: change z_index or k_rows')

    naive_dx, naive_dy = naive_stable(projections, **(naive_params or {}))
    naive_dx = remove_translation(naive_dx, thetas)

    stabilized = shift_projections(projections, naive_dx.astype(np.float32), naive_dy.astype(np.float32))
    sinograms = np.ascontiguousarray(np.swapaxes(stabilized[:, x_rows], 0, 1)) # (n_rows, n_angles, W)
    del stabilized
    gd_dx = None
    for params in gd_params:
        gd_dx = x_gd_correction(sinograms, thetas, gd_dx, sigma=sigma, normalize=normalize, pin=pin,
                                verbose=verbose, device=device, **params)

    gd_dy = np.zeros(len(thetas))
    if vertical:
        rows = rows_for_y(projections, naive_dx - gd_dx, naive_dy, z_index, k_rows)
        gd_dy = y_gd_correction(rows, thetas, circle_ratio=gd_params[0].get('circle_ratio', 1.0),
                                region_crop=gd_params[0].get('region_crop'), normalize=normalize, verbose=verbose, device=device).astype(np.float64)

    return dict(naive_dx=naive_dx, naive_dy=naive_dy, gd_dx=gd_dx, gd_dy=gd_dy,
                dx=naive_dx - gd_dx, dy=naive_dy - gd_dy)

def reconstruct(projections, thetas, dx, dy, rows=None, batch_size=32):
    '''
    Filtered backprojection of the aligned projections. The vertical shift is applied to the images,
    the horizontal one during backprojection as an offset of the detector coordinate

    args:
        dx, dy: (n_angles, ) total shifts as returned by correct(); zeros reconstruct the scan as measured
        rows: detector rows to reconstruct, all if None

    return:
        (len(rows), W, W) array of slices
    '''
    projections = np.asarray(projections, dtype=np.float32)
    rows = np.arange(projections.shape[1]) if rows is None else np.atleast_1d(rows)
    dx, dy = np.asarray(dx, dtype=np.float32), np.asarray(dy, dtype=np.float32)

    if np.any(dy != 0):
        projections = shift_projections(projections, dy=dy)

    slices = list()
    for start in range(0, len(rows), batch_size):
        sinograms = np.swapaxes(projections[:, rows[start:start + batch_size]], 0, 1) # (N, n_angles, W)
        slices.append(FBP(sinograms).run(thetas, -dx))

    return np.concatenate(slices)
