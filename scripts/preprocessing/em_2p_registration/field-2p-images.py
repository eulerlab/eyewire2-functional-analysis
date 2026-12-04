# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: eyewire2-functional-analysis
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 2p fields in the retinal frame: images for the field-overview panels
#
# The high-res OGB-1 / SR101 scans of the 5 GCL fields (`M1_RR_GCL*_HR`), placed in the retinal frame
# (temporal-nasal, ventral-dorsal um) and scaled exactly as in the EM-frame export of `field-overlays.py`
# (OGB-1: log scale 0-1; SR101: OGB-1 crosstalk regressed out, robust SDs). Each HR scan is registered
# (translation only) to the field's mean image, as in `field-overlays.py`.
#
# Written to `<data-2p>/em_2p_field_overlays/<field>_retina.npz`: `ogb`, `sr101` (float16, NaN outside the
# scan) on an axis-aligned grid at the HR pixel size (row 0 = dorsal, col 0 = temporal) and `extent_um`
# (tn0, tn1, vd0, vd1; matplotlib `imshow(..., extent=extent_um)`). Used by
# `eyewire2-figures/notebooks/plot_RGC_mapping.ipynb` (Fig. 1 retina / field panels).

# %%
import glob
import os

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from eyewire2_functional_analysis import data_loader, image_mosaics as im
from eyewire2_functional_analysis.paths import PROJECT_ROOT

WORKSPACE = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
RAW_2P_DIR = os.path.join(WORKSPACE, "data", "2p-data-franke", "20181011", "2")
EXPORT_DIR = os.path.join(data_loader.DATA_2P, "em_2p_field_overlays")
OGB, SR101 = 0, 1
FIELDS = [f"GCL{i}" for i in range(5)]


# %% Same as field-overlays.py
def scale01(img, lo_pct=0.5, hi_pct=99.5):
    lo, hi = np.nanpercentile(img, [lo_pct, hi_pct])
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def log_scaled(img):
    lg = np.log1p(np.clip(img - np.percentile(img, 0.5), 0, None))
    return scale01(lg, 0.5, 99.8)


def remove_crosstalk(sr, ogb):
    """SR101 minus its linear fit on OGB-1, in units of the robust SD of the residual."""
    a, b = np.polyfit(ogb.ravel().astype(float), sr.ravel().astype(float), 1)
    res = sr - (a * ogb + b)
    res = res - np.median(res)
    return res / (1.4826 * np.median(np.abs(res))), a


def field_affine(fr):
    """Pixel (row, col) of the df_fields images (ch0_average, roi_mask) -> retinal (tn, vd)."""
    n0, n1 = fr["roi_mask"].shape
    px = fr["pixel_size_um"]
    return np.array([[px, 0.0, fr["field_temporal_nasal_pos_um"] - n0 / 2 * px],
                     [0.0, -px, fr["field_ventral_dorsal_pos_um"] + n1 / 2 * px]])


def register_to_field(hr, fr, A_f, n_iter=2):
    """Translate the HR scan (in the retinal frame) onto the field's mean image. Returns the affine."""
    ref = fr["ch0_average"]
    img = ndimage.gaussian_filter(hr.images[OGB], 0.5 * fr["pixel_size_um"] / hr.pixel_size_um)  # anti-alias
    A = hr.affine.copy()
    for _ in range(n_iter):
        a = im.warp_into_frame(img, A, A_f, ref.shape)
        sh, _, _ = phase_cross_correlation(ref, np.where(np.isfinite(a), a, np.nanmedian(a)),
                                           upsample_factor=20, normalization=None)
        A[:, 2] += A_f[:, :2] @ sh
    return A


# %%
_, df_fields, _ = data_loader.load_all_dfs(data_loader.DATA_2P)
df_fields = df_fields.set_index("field")
prep = im.read_preparation(glob.glob(os.path.join(RAW_2P_DIR, "*.ini"))[0])

for f in FIELDS:
    fr = df_fields.loc[f]
    hr = im.load_scan(os.path.join(RAW_2P_DIR, "Raw", f"M1_RR_{f}_HR.smp"), prep, channels=(OGB, SR101))
    A_hr = register_to_field(hr, fr, field_affine(fr))
    sr, _ = remove_crosstalk(hr.images[SR101], hr.images[OGB])
    # axis-aligned retinal grid around the (registered) scan footprint, at the HR pixel size
    n0, n1 = hr.shape
    corners = im.apply_affine(A_hr, np.array([[-.5, -.5], [-.5, n1 - .5], [n0 - .5, n1 - .5], [n0 - .5, -.5]]))
    res = hr.pixel_size_um
    (tn0, vd0), (tn1, vd1) = corners.min(0), corners.max(0)
    shape = (int(np.ceil((vd1 - vd0) / res)), int(np.ceil((tn1 - tn0) / res)))
    A_out = np.array([[0.0, res, tn0 + res / 2], [-res, 0.0, vd1 - res / 2]])  # row -> -vd, col -> tn
    ogb = im.warp_into_frame(log_scaled(hr.images[OGB]), A_hr, A_out, shape)
    sr = im.warp_into_frame(sr, A_hr, A_out, shape)
    extent = [tn0, tn0 + shape[1] * res, vd1 - shape[0] * res, vd1]
    np.savez_compressed(os.path.join(EXPORT_DIR, f"{f}_retina.npz"), ogb=ogb.astype(np.float16),
                        sr101=sr.astype(np.float16), extent_um=np.array(extent))
    print(f"{f}: {shape} px of {res:.3f} um, extent tn {extent[0]:.0f}..{extent[1]:.0f}, "
          f"vd {extent[2]:.0f}..{extent[3]:.0f} um")
print(f"wrote {EXPORT_DIR}")
