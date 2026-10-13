# Vibration correction for X-ray nanotomography by gradient descent

Code of the method described in the manuscript *Vibration Correction in Synchrotron X-ray Nanotomography by Gradient Descent* (in preparation).

In a nanotomography scan the sample moves by an unknown amount between projections. This code estimates one horizontal and one vertical displacement per projection, so that filtered backprojection of the shifted projections gives a sharp volume. It needs no markers and tracks no features across the rotation. It assumes parallel-beam geometry, known projection angles and a rotation axis parallel to the vertical axis of the detector.

The method has three steps.

1. **Naive stabilization.** Keypoints (SIFT or ORB) are matched between neighboring projections, and the pairwise offsets are accumulated along the scan. This gives a rough displacement for every projection.
2. **Horizontal step.** The sinogram of one detector row is ramp-filtered, smoothed with a Gaussian along the detector and resampled on a grid four times finer. The displacements are then refined by gradient descent, from coarse to fine scales. The loss is the total variation of the slice that is backprojected from the shifted sinogram.
3. **Vertical step** (optional). The same descent on the rows around that slice refines the vertical displacements.

![Correction of simulated vibration on the synthetic lung CT data](docs/lung_correction.png)

*Correction of simulated vibration on the synthetic lung CT data. One reconstructed slice (a) from the uncorrected projections, (b) after naive stabilization, (c) after the horizontal step, (d) after the vertical step and (e) with the true displacements. The insets magnify the outlined region three times. (f) Horizontal and vertical displacement error of the uncorrected projections, after naive stabilization and after both steps, for each of six sets of simulated displacements, without added noise. The CT volume is from the Lung-PET-CT-Dx collection of The Cancer Imaging Archive (CC BY 4.0).*

## Files

| File | Content |
|---|---|
| `shake_correction.py` | The method: `naive_stable`, `x_gd_correction`, `y_gd_correction`, and `correct` and `reconstruct`, which run the steps and apply the result |
| `cuda_recon.py` | Filtered backprojection on the GPU for the final reconstruction |
| `datasets.py` | The settings of the paper for every data set, and readers for the file formats of the scans |
| `run.py` | Command line: estimate the displacements of a scan and reconstruct slices |
| `make_lung.py` | Builds the synthetic data of the paper from a public CT volume |
| `demo.py` | Check of the installation on a small synthetic object, no data needed |
| `scripts/install_torch_radon.sh` | Builds torch-radon |

## Installation

An NVIDIA GPU with the CUDA toolkit is required. The results of the paper were produced with Python 3.11, PyTorch 2.13.0 for CUDA 12.9, TorchRadon 1.0.0, OpenCV 4.14.0, SciPy 1.17.1, NumPy 2.2.6 and CuPy 14.2.0, on one GeForce RTX 5060 Ti with 16 GB of memory.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129
```

```bash
scripts/install_torch_radon.sh
```

[torch-radon](https://github.com/matteo-ronchetti/torch-radon) provides the differentiable backprojection and has to be compiled. The script clones it, builds it for the active Python environment and adds it to the path. It records the build that worked on our machine: it needs `nvcc` in `$CUDA_HOME` (default `/usr/local/cuda`) and conda, from which it takes GCC 13. On another system the installer of torch-radon itself may be enough.

`pydicom` is needed only by `make_lung.py`, and `xrmreader` with `dxchange` only to read `.txrm` and `.xrm` files. Both can be removed from `requirements.txt` if they are not used.

Then check the installation:

```bash
python demo.py
```

The demo projects a sphere filled with small spheres at 180 angles, displaces every projection by up to 8 pixels on both axes, runs the three steps and prints the remaining error. It should print values close to these (runs differ slightly, see Limits):

```
uncorrected          horizontal   4.82 px, vertical   4.63 px
naive stabilization  horizontal   0.51 px, vertical   0.66 px
horizontal step      horizontal   0.07 px, vertical   0.66 px
both steps           horizontal   0.07 px, vertical   0.10 px
```

The slice before and after each step is written to `demo_out/`.

## Usage

### Command line

```bash
python run.py projections.npy --thetas thetas.npy --z-index 500 --scales 64 16 4 --sigma 3 --out out/scan --reconstruct 500
```

`projections.npy` holds the projections as an array `(n_angles, height, width)` and `thetas.npy` the angles in radians. `--z-index` is the detector row whose sinogram the horizontal step optimizes, `--scales` the number of projections per free parameter at each scale, from coarse to fine, and `--sigma` the Gaussian width in pixels. `--vertical` adds the vertical step, and `--constrained` switches on the two optional constraints (see below). `python run.py --help` lists every option.

The output folder receives the result of each step (`naive_dx.npy`, `naive_dy.npy`, `gd_dx.npy`, `gd_dy.npy`), the total displacements (`dx.npy`, `dy.npy`) and the slices asked for with `--reconstruct` (`recon_<row>.npy` and `.png`).

`--dataset` takes the settings of the paper for one of its data sets, and single options override them:

```bash
python run.py scan.txrm --background flat_field.xrm --dataset A4 --out out/A4 --reconstruct 510
```

### Python

```python
import torch
import datasets, shake_correction

projections, thetas = datasets.read_projections('scan.txrm', 'flat_field.xrm')
result = shake_correction.correct(projections, thetas, device=torch.device('cuda'), **datasets.SETTINGS['A4'])

aligned = shake_correction.shift_projections(projections, result['dx'], result['dy'])
volume = shake_correction.reconstruct(projections, thetas, result['dx'], result['dy'])
```

The steps can also be called one by one. `correct` shows the order and how their results are combined.

### Conventions

- Projections are `float32` arrays `(n_angles, height, width)`. They are the measured intensities, divided by the flat field where one exists and scaled to the range from 0 to 1 over the whole scan. They are not converted to line integrals.
- Angles are in radians. A sinogram is `projections[:, row, :]`.
- `dx` is horizontal and `dy` vertical, in pixels, one value per projection. `shift_projections(projections, dx, dy)` moves the images, and the totals returned by `correct` are in this sign.
- `gd_dx` and `gd_dy` are the refinements of the two descent steps. They have the opposite sign: the totals are `dx = naive_dx - gd_dx` and `dy = naive_dy - gd_dy`.
- Two parts of the displacements do not change the quality of the reconstruction and are not determined: a horizontal part `b cos θ + c sin θ`, which translates the object within the slice, and a constant vertical part, which selects another slice. A constant horizontal part is an error of the rotation axis, and the horizontal step corrects it.

## Settings

The settings that differ between the data sets of the paper are in `datasets.SETTINGS`:

| Data set | Keypoints (threshold, layers, blur) | k_max | Row z₀ | Scales | Iterations | Mask radius | σ (pixels) | Vertical step |
|---|---|---|---|---|---|---|---|---|
| Lung (synthetic) | SIFT (0.005, 10, 0.8) | 10 | 100 | 64, 32, 4 | 1,000 | 1 | 2 | yes |
| LungNoisy | SIFT (0.005, 10, 2.4) | 10 | 100 | 64, 32, 4 | 1,000 | 1 | 2 | yes |
| HeLa1 | ORB | 2 | 430 | 64, 32, 16, 4, 2 | 1,000 | 1 | 3 | yes |
| HeLa2 | ORB | 2 | 500 | 64, 32, 16, 4, 2 | 1,000 | 1 | 3 | yes |
| A1 | SIFT (0.04, 8, 1.0) | 2 | 500 | 16 | 500 | 0.8 | 3 | no |
| A2 | SIFT (0.04, 8, 1.0) | 2 | 765 | 8 | 500 | 1 | 3 | no |
| A4 | SIFT (0.04, 8, 1.6) | 2 | 510 | 64, 16, 4 | 1,000 | 0.8 | 3 | no |
| A6 | SIFT (0.04, 8, 1.0) | 2 | 500 | 64, 16, 4 | 1,000 | 1 | 3 | no |
| A7 | SIFT (0.04, 8, 1.0) | 2 | 200 | 64, 16, 4 | 1,000 | 1 | 3 | no |
| B2 | SIFT (0.04, 8, 1.6) | 2 | 500 | 32, 8 | 1,000 | 1 | 3 | no |

On A2 the loss is restricted to columns 300 to 500 and rows 300 to 550 of the slice. The paper shows A6 without its last 22 projections (`--keep 267`), on which naive stabilization fails. The last column says whether the paper shows the scan with the vertical step: its gain is established on the synthetic data, and on the synchrotron scans it is an optional correction that depends on the data.

For a new scan:

- **Scales.** A scale factor must not exceed the number of projections. The scans of the paper with about 300 projections used two or three scales, such as 64, 16, 4.
- **Gaussian width σ.** We suggest three runs with σ = 3 pixels on a 1,024-pixel detector, or 2 pixels on a 512-pixel detector. Accept the result when the three sets of displacements agree within 0.5 pixels (root mean square, after the fitted `b cos θ + c sin θ` has been removed from their difference) and no displacement exceeds 300 pixels. Otherwise increase σ by 1 pixel. This procedure was derived on the scans of the paper and has not been tested on others.
- **Vertical step.** It reads 12 rows above and below the row z₀ (`k_rows`). The window has to be wider than the vertical error that remains after naive stabilization.
- **Noisy projections.** With the default first blur, SIFT can return mostly keypoints of the noise. Raise `sigma` in `naive_params` (see `LungNoisy`).
- **Keypoints.** `naive_stable` prints a warning when projections cannot be matched with their predecessor. If this happens for more than a few projections, change the detector or its parameters.

### Optional constraints

The total variation also falls when structure leaves the field of view, and the descent can run away in this direction. Two constraints of the horizontal step counter it, and they are meant to be used together (`--constrained`, or `constrained=True` in `correct`). The loss is divided by the root-mean-square gradient of the slice, and the part `b cos θ + c sin θ` is removed from the displacement curve at every iteration, so the descent cannot translate the object.

On the synthetic data the constraints reduced the number of failed runs under noise and in most cases of the stress test (truncated detector, limited angular range). All synchrotron results of the paper were obtained without them, and on two of the scans (A4 and the trimmed A6) the constrained variant ended at a different result. They restrict the descent and are not a default.

## Synthetic data of the paper

The synthetic data are built from the CT volume of subject `Lung_Dx-B0036` of the [Lung-PET-CT-Dx](https://www.cancerimagingarchive.net/collection/lung-pet-ct-dx/) collection of The Cancer Imaging Archive, which is public.

```bash
python make_lung.py path/to/Lung_Dx-B0036 data/lung_s43 --seed 43
```

```bash
python run.py data/lung_s43/projections.npy --thetas data/lung_s43/thetas.npy --dataset Lung --true-shifts data/lung_s43/true_dx.npy data/lung_s43/true_dy.npy --out out/lung_s43 --reconstruct
```

`--seed` is the jitter seed (42 to 47 in the paper) and `--noise` the standard deviation of the added noise (0.005, 0.01 and 0.015 in the paper, with `--dataset LungNoisy`). With `--true-shifts`, `run.py` prints the displacement error after each step. One run of the commands above gave 0.24 pixels horizontally and 0.20 pixels vertically. The paper reports medians over six seeds and three runs each.

This repository holds the method only. The PSNR evaluation, the other ways of reading the sinogram that the paper compares (including the SIREN), the joint iterative reprojection baseline and the stress test are not included.

## Synchrotron scans

The eight scans (HeLa1, HeLa2, A1, A2, A4, A6, A7, B2) are from Cheng et al., *PLoS ONE* 2014, and are not distributed with this code. See the Data availability statement of the paper. `datasets.read_projections` reads their formats: `.txrm` with an `.xrm` flat field, `.ipt`, `.ipt3` (1,024 × 1,024 pixels, 16 bits) and a video of the projections, which is how A7 was processed.

## Limits

- **The object moves within the slice.** Without the constraints the horizontal step leaves the object translated, by 54 to 212 pixels on the synthetic data (512-pixel detector). The reconstruction is sharp but off center, and structure can leave the field of view. The constraints keep the object where naive stabilization put it.
- **Runs differ.** Neither descent step draws random numbers, yet repeated runs differ slightly because of non-deterministic GPU operations. Naive stabilization with SIFT is not deterministic either, and the descent does not remove its differences between single projections, because the refinement has one free parameter for every few projections at its finest scale. Compare more than one run.
- **A starting alignment is needed.** The descent refines the result of naive stabilization and was not tested without it.
- **Noise, truncation and limited angle.** On the synthetic data the method fails in a growing share of runs as noise is added (tested up to 1.5% of the largest projection value). It also fails there when the detector is cut to half its width or less, and at every limited angular range tested (±80° to ±60°). The synchrotron scans of the paper are truncated and partly limited in angle, and the method works on them. The paper reports these tests.
- **Detector width.** `cuda_recon.FBP` rejected widths that are not a multiple of 8 pixels on our GPU (`cudaErrorInvalidValue`). Crop or pad the projections if this happens.
- **Orientation.** `cuda_recon.FBP` counts the angles from the first projection, so a scan that starts at −70° is reconstructed rotated by 70° against the laboratory frame.

## License

This code is released under the MIT License (see `LICENSE`). torch-radon is licensed under the GNU General Public License v3.0. It is not part of this repository and is downloaded by the install script.
