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
# # 2p fields on EM: image overlays
#
# Each of the 5 GCL fields drawn on the EM volume at its 2p focal plane, with
# the field's affine 2p -> EM map and focal plane from `roi-match-check.py`
# (`roi_match_fields.yaml`). If the map and the ROI <-> cell matches are
# right, somata coincide in the two images and every ROI outline sits on the
# EM cell it was matched to.
#
# - **2p**: the high-res OGB-1 scan of each field (`M1_RR_GCL*_HR`, zoom
#   0.76, 0.18 um/px, mean of 10 frames). It was recorded separately from
#   the functional scans the ROIs were drawn on, so it is first registered
#   (translation only) to the field's mean image (`df_fields.ch0_average`).
# - **ROIs**: outlines of the `df_fields.roi_mask` ROIs.
# - **EM**: the nuc-finder GCL tile slices (5 depths per tile at the
#   10-90th percentile of GCL soma depth). Per pixel, the slice nearest the
#   field's focal plane is shown (64 nm/px). EM soma outlines: the
#   master-sheet nucleus segments in those slices plus the segment around
#   each nucleus.
#
# Besides the pictures, one number per field that does not use the ROIs or
# the matches: the shift at which the 2p image best correlates with the EM
# nucleus map (all nuclei).
#
# Figures go to `./figures/field_overlays/`; EM composites are cached in
# `<workspace>/data/em-2p-field-overlays/`.

# %%
import glob
import hashlib
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.path import Path
from scipy import ndimage
from skimage.measure import find_contours
from skimage.registration import phase_cross_correlation

from eyewire2_functional_analysis import data_loader, image_mosaics as im
from eyewire2_functional_analysis.paths import PROJECT_ROOT

# %%
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures", "field_overlays")
os.makedirs(FIG_DIR, exist_ok=True)
FIELDS_FILE = os.path.join(HERE, "roi_match_fields.yaml")
CHECK_FILE = os.path.join(HERE, "roi_match_check.csv")

WORKSPACE = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
RAW_2P_DIR = os.path.join(WORKSPACE, "data", "2p-data-franke", "20181011", "2")
CACHE_DIR = os.path.join(WORKSPACE, "data", "em-2p-field-overlays")
os.makedirs(CACHE_DIR, exist_ok=True)
with open(os.path.join(WORKSPACE, "config.yaml")) as f:
    NUC_FINDER_OUTPUT = yaml.safe_load(f)["data"]["nuc_finder_output"]
EM_TILES_DIR = os.path.join(NUC_FINDER_OUTPUT, "GCL", "tiles")
NUCLEI_FILE = os.path.join(NUC_FINDER_OUTPUT, "known", "known_ids.csv")

VOXEL_UM = np.array(im.EM_VOXEL_NM) / 1000
EM_DS = 4  # EM composite: 4 * 16 nm = 64 nm/px
RES = VOXEL_UM[0] * EM_DS
GCL_SLICES = ["zp010", "zp022", "zp050", "zp078", "zp090"]
MARGIN_UM = 4  # EM shown around the field
OGB, SR101 = 0, 1  # 2p channels: OGB-1 (cells), SR101 (blood vessels)
CROP_HALF_UM = 11  # gallery crops
SHIFT_SEARCH_UM = 6  # image-based residual: +- shifts of 2p vs EM nuclei
SHIFT_STEP_UM = 0.25

CLASS_COLORS = {"confirmed": "yellow", "offset": "darkorange", "ambiguous": "deeppink", "conflict": "red",
                "no EM cell (sheet)": "violet", "unmatched": "0.6"}


def savefig(name, dpi=150):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"wrote {path}")


def scale01(img, lo_pct=0.5, hi_pct=99.5):
    lo, hi = np.nanpercentile(img, [lo_pct, hi_pct])
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def vox_to_um(s):
    return np.array([float(v) for v in s.split(",")]) * VOXEL_UM


# %% [markdown]
# ## Data

# %%
df_rois, df_fields, _ = data_loader.load_all_dfs(data_loader.DATA_2P)
df_rois = df_rois[["field", "roi_id", "temporal_nasal_pos_um", "ventral_dorsal_pos_um"]].copy()  # drop traces (memory)
df_fields = df_fields.set_index("field")
with open(FIELDS_FILE) as f:
    fits = yaml.safe_load(f)
FIELDS = list(fits)
check = pd.read_csv(CHECK_FILE)
for c in ["pred_em", "assigned_nuc", "alt_nuc", "hungarian_nuc"]:
    check[c] = [vox_to_um(s) if isinstance(s, str) and s else None for s in check[c]]

# Nucleus segment IDs of all master-sheet nuclei, current and past (tile slices were downloaded on
# different days; root IDs are immutable, so any listed ID found in a slice is that nucleus).
known = pd.read_csv(NUCLEI_FILE, low_memory=False)
# root IDs exceed float64 precision: read them as integers
df_map = pd.read_csv(os.path.join(data_loader.DATA_SS, data_loader.MAP_SHEET),
                     dtype={"Latest SegID": "UInt64", "Latest NucID": "UInt64"})
NUC_IDS = np.unique(np.r_[known.loc[known["kind"] == "nuc", "id"].to_numpy(np.uint64),
                          df_map["Latest NucID"].dropna().to_numpy(np.uint64)])
print(f"{len(NUC_IDS)} nucleus segment IDs")
SHEET_SEG_ID = {(r["2p-Field"], int(r["2p-ROI"])): int(r["Latest SegID"])
                for _, r in df_map.dropna(subset=["2p-ROI", "Latest SegID"]).iterrows()}

tiles = im.list_em_tiles(EM_TILES_DIR)
prep = im.read_preparation(glob.glob(os.path.join(RAW_2P_DIR, "*.ini"))[0])


# %% [markdown]
# ## 2p placement
#
# `df_fields` images: pixel `(i, j)` lies `(i - n/2) * px` temporal-nasal and
# `-(j - n/2) * px` ventral-dorsal of the field centre (djimaging's ROI
# position convention; reproduces the `df_rois` ROI positions exactly).
# The HR scan is placed by its own stage position, then shifted onto the
# field's mean image (phase correlation on the field grid).

# %%
def field_affine(fr):
    """Pixel (row, col) of the df_fields images (ch0_average, roi_mask) -> retinal (tn, vd)."""
    n0, n1 = fr["roi_mask"].shape
    px = fr["pixel_size_um"]
    return np.array([[px, 0.0, fr["field_temporal_nasal_pos_um"] - n0 / 2 * px],
                     [0.0, -px, fr["field_ventral_dorsal_pos_um"] + n1 / 2 * px]])


def roi_outlines(mask, roi_id):
    """Outline(s) of one ROI of a djimaging roi_mask (ROI pixels == -roi_id), as (row, col) vertices."""
    return [c - 1 for c in find_contours(np.pad(mask == -roi_id, 1).astype(float), 0.5)]


def register_to_field(hr, fr, A_f, n_iter=2):
    """Translate the HR scan (in the retinal frame) onto the field's mean image.
    Returns (affine, shift tn/vd um, correlation before, after)."""
    ref = fr["ch0_average"]
    img = ndimage.gaussian_filter(hr.images[OGB], 0.5 * fr["pixel_size_um"] / hr.pixel_size_um)  # anti-alias

    def on_field(A):
        return im.warp_into_frame(img, A, A_f, ref.shape)

    def corr(a):
        ok = np.isfinite(a)
        return float(np.corrcoef(a[ok], ref[ok])[0, 1])

    A = hr.affine.copy()
    r_before = corr(on_field(A))
    for _ in range(n_iter):
        a = on_field(A)
        sh, _, _ = phase_cross_correlation(ref, np.where(np.isfinite(a), a, np.nanmedian(a)),
                                           upsample_factor=20, normalization=None)
        A[:, 2] += A_f[:, :2] @ sh  # moving content at field pixel p belongs at p + sh
    return A, A[:, 2] - hr.affine[:, 2], r_before, corr(on_field(A))


fields = {}
for f in FIELDS:
    fr = df_fields.loc[f]
    A_f = field_affine(fr)
    rois = df_rois[df_rois["field"] == f]
    err = max(np.abs(im.apply_affine(A_f, np.argwhere(fr["roi_mask"] == -r.roi_id).mean(0)[None])[0]
                     - [r.temporal_nasal_pos_um, r.ventral_dorsal_pos_um]).max() for r in rois.itertuples())
    assert err < 0.05, (f, err)
    hr = im.load_scan(os.path.join(RAW_2P_DIR, "Raw", f"M1_RR_{f}_HR.smp"), prep, channels=(OGB, SR101))
    A_hr, shift, r0, r1 = register_to_field(hr, fr, A_f)
    A_em = np.array(fits[f]["affine_2p_to_em"])
    n0, n1 = fr["roi_mask"].shape
    corners = np.array([[-.5, -.5], [-.5, n1 - .5], [n0 - .5, n1 - .5], [n0 - .5, -.5], [-.5, -.5]])
    fields[f] = {"fr": fr, "A_f": A_f, "hr": hr, "A_hr": A_hr, "A_em": A_em,
                 "plane": np.array(fits[f]["focal_plane_z_um"]),
                 "outline": im.apply_affine(im.compose_affines(A_em, A_f), corners)}
    print(f"{f}: HR scan shifted by ({shift[0]:+.2f}, {shift[1]:+.2f}) um (tn, vd) onto the field mean image; "
          f"correlation {r0:.2f} -> {r1:.2f}")


# %% [markdown]
# ## EM at the focal plane
#
# The tile slices are flat per tile (64 um), the focal plane is tilted in EM
# (the GCL is), so per pixel the slice nearest the plane is used; the
# remaining depth error is mapped below (`dz`).

# %%
def em_window(outline):
    (x0, y0), (x1, y1) = outline.min(0) - MARGIN_UM, outline.max(0) + MARGIN_UM
    return int(y0 // RES), int(np.ceil(y1 / RES)), int(x0 // RES), int(np.ceil(x1 / RES))


def window_affine(win):
    """Pixel (row, col) of a window of the global EM_DS grid -> EM (x, y) um (pixel centres)."""
    r0, _, c0, _ = win
    return im.frame_affine(((c0 + 0.5) * RES, (r0 + 0.5) * RES), RES)


def window_extent(win):
    r0, r1, c0, c1 = win
    return [c0 * RES, c1 * RES, r1 * RES, r0 * RES]


def em_at_plane(win, plane):
    """EM slice composite on `win`: per pixel the GCL slice nearest the focal plane.
    Returns em (float32, NaN: no tile), seg (root IDs, 0: none) and dz (slice z - focal plane z, um)."""
    r0, r1, c0, c1 = win
    shape = (r1 - r0, c1 - c0)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    zp = plane[0] * (cc + 0.5) * RES + plane[1] * (rr + 0.5) * RES + plane[2]
    em = np.full(shape, np.nan, np.float32)
    seg = np.zeros(shape, np.uint64)
    dz = np.full(shape, np.nan, np.float32)
    step = im.EM_TILE_STEP // EM_DS
    owner_r, owner_c = rr // step, cc // step
    by_rc = {(t.row, t.col): t for t in tiles}
    for row, col in sorted(set(zip(owner_r.ravel(), owner_c.ravel()))):
        t = by_rc.get((row, col))
        names = [z for z in GCL_SLICES if t is not None and z in t.slices and t.has(z)]
        if not names:
            continue
        own = (owner_r == row) & (owner_c == col)
        zs = np.array([t.slices[z] for z in names]) * VOXEL_UM[2]
        nearest = np.full(shape, -1)
        nearest[own] = np.argmin(np.abs(zp[own][:, None] - zs[None]), axis=1)
        for k, z in enumerate(names):
            sel = nearest == k
            if not sel.any():
                continue
            lr, lc = rr[sel] - t.y_start // EM_DS, cc[sel] - t.x_start // EM_DS
            e = im._block_reduce(im._load_em_png(t.file(z, "em.png")).T, EM_DS, "mean")  # (x, y) -> (y, x)
            s = np.load(t.file(z, "seg.npz"))["arr_0"].T[EM_DS // 2::EM_DS, EM_DS // 2::EM_DS]
            em[sel] = e[lr, lc]
            seg[sel] = s[lr, lc]
            dz[sel] = zs[k] - zp[sel]
    return em, seg, dz


for f, d in fields.items():
    d["win"] = em_window(d["outline"])
    key = hashlib.md5(repr((d["win"], np.round(d["plane"], 6).tolist(), GCL_SLICES, EM_DS)).encode()).hexdigest()[:8]
    path = os.path.join(CACHE_DIR, f"em_{f}_{key}.npz")
    if not os.path.exists(path):
        em, seg, dz = em_at_plane(d["win"], d["plane"])
        np.savez_compressed(path, em=em.astype(np.float16), seg=seg, dz=dz.astype(np.float16))
        print(f"wrote {path}")
    z = np.load(path)
    d["em"], d["seg"], d["dz"] = z["em"].astype(np.float32), z["seg"], z["dz"].astype(np.float32)
    d["em"][d["em"] < 1] = np.nan  # zero padding of the EM volume (no data)
    d["inside"] = Path(d["outline"]).contains_points(im.apply_affine(window_affine(d["win"]), np.argwhere(
        np.ones(d["em"].shape, bool)))).reshape(d["em"].shape)
    adz = np.abs(d["dz"][d["inside"]])
    zc = np.c_[d["outline"][:4], np.ones(4)] @ d["plane"]
    print(f"{f}: focal plane at EM z {zc.min():.1f}-{zc.max():.1f} um | |slice z - focal plane z| inside the field: "
          f"median {np.nanmedian(adz):.2f} um, 90% {np.nanpercentile(adz, 90):.2f} um, max {np.nanmax(adz):.2f} um")
    del d["dz"]  # only needed for this summary


# %% [markdown]
# ### EM cells
#
# Nuclei are separate segments in this segmentation, lying inside their
# cell's segment. Each matched ROI's EM cell is drawn as its nucleus and its
# cell segment (the sheet's `Latest SegID`) in the slice: the piece of that
# segment nearest the nucleus centre, with the nucleus filled in, within
# `SOMA_MAX_UM` of the centre, i.e. mostly the soma in this layer. Where the
# sheet's Seg ID is not in the slice (edited since the slice was downloaded)
# and for cells without a sheet entry, the cell segment is the one most
# common in a thin ring around the nucleus.

# %%
SOMA_MAX_UM = 12.0  # cell segment drawn up to this far from the nucleus centre
NUC_SNAP_UM = 1.5  # nucleus segment searched this far from the listed nucleus centre
SOMA_RING_UM = (0.15, 0.6)  # ring around the nucleus that names the cell segment


def cell_masks(seg, is_nuc, rc, sid=None):
    """Nucleus and cell segment of the EM cell whose nucleus centre is at pixel rc = (row, col).

    Returns crop-sized boolean masks `soma` (cell segment piece nearest the centre, nucleus and other
    holes filled) and `nucleus`, the crop `offset`, the cell segment ID used and its `source`
    ("sheet": `sid` found in the slice, "ring": segment around the nucleus, "nucleus only", "none").
    """
    h = int(SOMA_MAX_UM / RES)
    r0, c0 = max(rc[0] - h, 0), max(rc[1] - h, 0)
    s = seg[r0:rc[0] + h + 1, c0:rc[1] + h + 1]
    nuc = is_nuc[r0:rc[0] + h + 1, c0:rc[1] + h + 1]
    out = {"soma": np.zeros(s.shape, bool), "nucleus": np.zeros(s.shape, bool), "offset": (r0, c0), "sid": 0,
           "source": "none"}
    if s.size == 0 or not (0 <= rc[0] - r0 < s.shape[0] and 0 <= rc[1] - c0 < s.shape[1]):
        return out
    yy, xx = np.indices(s.shape)
    d2 = ((yy - (rc[0] - r0)) ** 2 + (xx - (rc[1] - c0)) ** 2) * RES ** 2
    if nuc.any():
        j = np.unravel_index(np.argmin(np.where(nuc, d2, np.inf)), s.shape)
        if d2[j] <= NUC_SNAP_UM ** 2:
            lab, _ = ndimage.label(s == s[j])
            out["nucleus"] = lab == lab[j]
    if sid is not None and (s == sid).any():
        out["source"] = "sheet"
    else:
        sid = None
        if out["nucleus"].any():
            dist = ndimage.distance_transform_edt(~out["nucleus"]) * RES
            v = s[(dist > SOMA_RING_UM[0]) & (dist < SOMA_RING_UM[1]) & ~nuc & (s != 0)]
            if len(v):
                u, cnt = np.unique(v, return_counts=True)
                sid, out["source"] = u[np.argmax(cnt)], "ring"
    if sid is None:
        out["soma"] = out["nucleus"]
        out["source"] = "nucleus only" if out["nucleus"].any() else "none"
        return out
    cand = ((s == sid) | out["nucleus"]) & (d2 <= SOMA_MAX_UM ** 2)
    lab, _ = ndimage.label(cand)
    j = np.unravel_index(np.argmin(np.where(cand, d2, np.inf)), s.shape)
    out["soma"] = ndimage.binary_fill_holes(lab == lab[j])
    out["sid"] = int(sid)
    return out


def mask_outlines(mask, offset, win):
    """Outline(s) of a crop mask in EM um."""
    A = window_affine(win)
    return [im.apply_affine(A, c - 1 + np.asarray(offset)) for c in find_contours(np.pad(mask, 1).astype(float), 0.5)]


def em_cell(d, nuc_xyz, sid=None):
    """Soma and nucleus outlines (EM um) of the EM cell with nucleus centre `nuc_xyz` (see cell_masks)."""
    rc = np.round(im.apply_affine(im.invert_affine(window_affine(d["win"])), [nuc_xyz[:2]])[0]).astype(int)
    m = cell_masks(d["seg"], d["is_nuc"], rc, sid)
    return {"soma": mask_outlines(m["soma"], m["offset"], d["win"]),
            "nucleus": mask_outlines(m["nucleus"], m["offset"], d["win"]), "source": m["source"], "sid": m["sid"]}


for f, d in fields.items():
    d["is_nuc"] = np.isin(d["seg"], NUC_IDS)
    sub = check[check["field"] == f].set_index("roi_id")
    d["check"] = sub
    d["cells"] = {rid: em_cell(d, r["assigned_nuc"], SHEET_SEG_ID.get((f, rid)))
                  for rid, r in sub.iterrows() if r["assigned_nuc"] is not None}
    src = pd.Series([c["source"] for c in d["cells"].values()]).value_counts()
    print(f"{f}: matched EM cells drawn by "
          + ", ".join(f"{k} {v}" for k, v in src.items()))


# %% [markdown]
# ### 2p in the EM frame
#
# OGB-1 brightness varies >10x between cells, so the HR image is shown on a
# log scale (above its 0.5th percentile), which makes the dim somata visible.
# For the green overlay on EM, the lower `OVERLAY_FLOOR_PCT` percent of it
# (neuropil, background) is cut, so only somata are coloured.

# %%
OVERLAY_FLOOR_PCT = 45


def log_scaled(img):
    lg = np.log1p(np.clip(img - np.percentile(img, 0.5), 0, None))
    return scale01(lg, 0.5, 99.8)


for f, d in fields.items():
    A_win = window_affine(d["win"])
    d["ogb"] = im.warp_into_frame(log_scaled(d["hr"].images[OGB]), im.compose_affines(d["A_em"], d["A_hr"]), A_win,
                                  d["em"].shape)
    d["ogb_overlay"] = scale01(d["ogb"], OVERLAY_FLOOR_PCT, 99.5)
    d["em01"] = scale01(d["em"])
    A_roi = im.compose_affines(d["A_em"], d["A_f"])
    d["rois"] = {rid: [im.apply_affine(A_roi, c) for c in roi_outlines(d["fr"]["roi_mask"], rid)]
                 for rid in d["check"].index}


# %% [markdown]
# ## Image-based residual
#
# Independent of the ROI outlines and of which cell each ROI was matched
# to: the 2p image is cross-correlated with the EM nucleus map (all nuclei
# in the slice, matched or not; OGB-1 fills the nucleus too) over small
# shifts inside the field. A peak at zero shift means the 2p image lies on
# the EM cells as mapped; the peak position is
# the residual offset of the whole image.

# %%
def shift_scores(a, b, max_px):
    """Pearson r of a(p) and b(p + s) over the finite overlap, for s in [-max_px, max_px]^2 (rows, cols)."""
    n0, n1 = a.shape
    out = np.full((2 * max_px + 1, 2 * max_px + 1), np.nan)
    for i, dy in enumerate(range(-max_px, max_px + 1)):
        for j, dx in enumerate(range(-max_px, max_px + 1)):
            aa = a[max(0, -dy):n0 - max(0, dy), max(0, -dx):n1 - max(0, dx)]
            bb = b[max(0, dy):n0 + min(0, dy), max(0, dx):n1 + min(0, dx)]
            ok = np.isfinite(aa) & np.isfinite(bb)
            out[i, j] = np.corrcoef(aa[ok], bb[ok])[0, 1]
    return out


def smooth_pool(x, sigma_um, pool):
    """NaN-aware Gaussian smoothing, then block-mean pooling (NaN where any input pixel was NaN)."""
    ok = np.isfinite(x)
    num = ndimage.gaussian_filter(np.where(ok, x, 0), sigma_um / RES)
    den = ndimage.gaussian_filter(ok.astype(float), sigma_um / RES)
    out = im._block_reduce(num / np.maximum(den, 1e-6), pool, "mean")
    out[im._block_reduce((~ok).astype(float), pool, "mean") > 0] = np.nan
    return out


POOL = int(round(SHIFT_STEP_UM / RES))
MAX_SHIFT_PX = int(SHIFT_SEARCH_UM / SHIFT_STEP_UM)
resid_rows = []
for f, d in fields.items():
    inner = ndimage.binary_erosion(d["inside"], iterations=int(SHIFT_SEARCH_UM / RES))
    a = smooth_pool(np.where(inner, d["ogb"], np.nan), 1.0, POOL)
    b = smooth_pool(np.where(np.isfinite(d["em"]), d["is_nuc"].astype(np.float32), np.nan), 1.0, POOL)
    sc = shift_scores(a, b, MAX_SHIFT_PX)
    i, j = np.unravel_index(np.nanargmax(sc), sc.shape)
    d["shift_scores"] = sc
    d["resid_shift"] = np.array([j - MAX_SHIFT_PX, i - MAX_SHIFT_PX]) * POOL * RES  # EM nuclei relative to 2p (x, y)
    resid_rows.append({"field": f, "r_at_0": sc[MAX_SHIFT_PX, MAX_SHIFT_PX], "r_peak": sc[i, j],
                       "shift_x_um": d["resid_shift"][0], "shift_y_um": d["resid_shift"][1],
                       "shift_um": np.linalg.norm(d["resid_shift"]),
                       "peak_at_search_edge": max(abs(i - MAX_SHIFT_PX), abs(j - MAX_SHIFT_PX)) == MAX_SHIFT_PX})
resid = pd.DataFrame(resid_rows).set_index("field")
print("2p image vs EM nuclei, residual shift of the whole image (EM nuclei relative to 2p):")
print(resid.round(2).to_string())


# %% [markdown]
# ## Figures
#
# Per field (`01_overlay_<field>.png`), top: whole field, bottom: a zoom.
# Left: 2p with the ROI outlines. Middle: EM with the EM cells matched to
# an ROI (cyan: cell segment, blue: nucleus) and the ROI outlines, coloured by the
# class of their match in `roi_match_check.csv` (non-confirmed ones
# labelled). Right: EM with the 2p image in green, no outlines.

# %%
def draw_rois(ax, d, color=None, lw=0.8, labels=True):
    for rid, cs in d["rois"].items():
        cls = d["check"].loc[rid, "class"]
        for xy in cs:
            ax.plot(*xy.T, c=color or CLASS_COLORS[cls], lw=lw)
        if labels and cls != "confirmed":
            p = np.vstack(cs).mean(0)
            ax.annotate(str(rid), p, xytext=(5, 5), textcoords="offset points", color=CLASS_COLORS[cls],
                        fontsize=9, fontweight="bold", annotation_clip=True)


SOMA_COLOR, NUC_COLOR = "cyan", "deepskyblue"


def draw_cell(ax, cell, color=SOMA_COLOR, nuc_color=NUC_COLOR, lw=1.4, fill_alpha=0.2, ls="-"):
    for xy in cell["soma"]:
        if fill_alpha:
            ax.fill(*xy.T, fc=color, alpha=fill_alpha, lw=0)
        ax.plot(*xy.T, c=color, lw=lw, ls=ls)
    for xy in cell["nucleus"]:
        ax.plot(*xy.T, c=nuc_color, lw=0.6 * lw, ls=ls)


def draw_cells(ax, d, **kw):
    for cell in d["cells"].values():
        draw_cell(ax, cell, **kw)


def overlay_rgb(em01, ogb01, em_w=0.75, g_w=0.75):
    rgb = np.repeat((np.nan_to_num(em01, nan=0.4) * em_w)[..., None], 3, axis=2).astype(np.float32)
    rgb[..., 1] += np.nan_to_num(ogb01) * g_w
    return np.clip(rgb, 0, 1)


def zoom_box(d, half_um=20):
    """(x0, x1, y1, y0) of a square around the field centre."""
    c = d["outline"][:4].mean(0)
    return c[0] - half_um, c[0] + half_um, c[1] + half_um, c[1] - half_um


for f, d in fields.items():
    ext = window_extent(d["win"])
    zb = zoom_box(d)
    fig, axs = plt.subplots(2, 3, figsize=(27, 19), gridspec_kw={"height_ratios": [1.15, 1]})
    for row, lim in enumerate([ext, zb]):
        ax = axs[row]
        ax[0].imshow(d["ogb"], cmap="gray", extent=ext, vmin=0, vmax=1)
        draw_rois(ax[0], d, color="yellow", lw=0.7, labels=False)
        ax[1].imshow(d["em01"], cmap="gray", extent=ext)
        draw_cells(ax[1], d, lw=1.6 if row else 1.0)
        draw_rois(ax[1], d, lw=1.8 if row else 0.8)
        ax[2].imshow(overlay_rgb(d["em01"], d["ogb_overlay"]), extent=ext)
        for a in ax:
            a.plot(*d["outline"].T, "--", c="m", lw=1)
            if row == 0:
                a.plot([zb[0], zb[1], zb[1], zb[0], zb[0]], [zb[2], zb[2], zb[3], zb[3], zb[2]], c="w", lw=1)
            a.set_xlim(lim[0], lim[1])
            a.set_ylim(lim[2], lim[3])
            a.set_xlabel("EM x (um)")
        ax[0].set_ylabel("EM y (um)")
    counts = d["check"]["class"].value_counts()
    axs[0, 0].set_title(f"{f}: 2p OGB-1 (high-res scan, log scale) + ROI outlines (yellow)")
    axs[0, 1].set_title("EM at the 2p focal plane + matched EM cells (cyan: Seg ID, blue: nucleus) + ROIs: "
                        + ", ".join(f"{counts.get(k, 0)} {k}" for k in CLASS_COLORS if counts.get(k, 0)), fontsize=10)
    axs[0, 2].set_title(f"EM + 2p (green); whole-image residual vs EM nuclei: "
                        f"{resid.loc[f, 'shift_um']:.2f} um (r {resid.loc[f, 'r_at_0']:.2f} -> {resid.loc[f, 'r_peak']:.2f})")
    for k, c in CLASS_COLORS.items():
        if counts.get(k, 0):
            axs[0, 1].plot([], [], c=c, label=f"ROI: {k}")
    axs[0, 1].plot([], [], c=SOMA_COLOR, label="EM cell (Seg ID) matched to an ROI")
    axs[0, 1].plot([], [], c=NUC_COLOR, label="its nucleus")
    axs[0, 1].legend(loc="lower left", fontsize=8, facecolor="0.3", labelcolor="w")
    plt.tight_layout()
    savefig(f"01_overlay_{f}.png", dpi=130)


# %% [markdown]
# All fields side by side (`02_all_fields.png`): top, EM + 2p (green) over
# the whole field; bottom, the zoom with ROI outlines (yellow) and the
# matched EM cells (cyan: cell segment, blue: nucleus).

# %%
fig, axs = plt.subplots(2, len(fields), figsize=(7 * len(fields), 13.5), gridspec_kw={"height_ratios": [1.15, 1]})
for j, (f, d) in enumerate(fields.items()):
    ext, zb = window_extent(d["win"]), zoom_box(d)
    axs[0, j].imshow(overlay_rgb(d["em01"], d["ogb_overlay"]), extent=ext)
    axs[0, j].plot(*d["outline"].T, "--", c="m", lw=1)
    axs[0, j].plot([zb[0], zb[1], zb[1], zb[0], zb[0]], [zb[2], zb[2], zb[3], zb[3], zb[2]], c="w", lw=1)
    axs[0, j].set_xlim(ext[0], ext[1])
    axs[0, j].set_ylim(ext[2], ext[3])
    n_conf = (d["check"]["class"] == "confirmed").sum()
    axs[0, j].set_title(f"{f}: EM + 2p OGB-1 (green); {n_conf} / {len(d['check'])} ROI matches confirmed")
    axs[1, j].imshow(d["em01"], cmap="gray", extent=ext)
    draw_cells(axs[1, j], d)
    draw_rois(axs[1, j], d, lw=1.8)
    axs[1, j].set_xlim(zb[0], zb[1])
    axs[1, j].set_ylim(zb[2], zb[3])
    axs[1, j].set_xlabel("EM x (um)")
axs[0, 0].set_ylabel("EM y (um)")
axs[1, 0].set_ylabel("EM y (um)")
axs[1, 0].set_title("zoom: EM + ROI outlines (yellow) + matched EM cells (cyan: Seg ID, blue: nucleus)", loc="left")
plt.tight_layout()
savefig("02_all_fields.png", dpi=110)


# %% [markdown]
# ## Flagged ROIs
#
# Every ROI whose match is not confirmed, as a 2p / EM pair of crops around
# the ROI (`03_flagged_rois.png`). 2p: ROI outline. EM: ROI outline, the
# assigned EM cell (cyan: cell segment and nucleus at this depth if cut,
# + nucleus centre) and the alternative (red, dashed: the nucleus the
# one-to-one assignment prefers, else the nearest other nucleus). `dz`: nucleus centre depth
# minus the focal-plane depth at the ROI.

# %%
CLASS_ORDER = ["conflict", "ambiguous", "no EM cell (sheet)", "offset"]
flagged = [(f, rid) for cls in CLASS_ORDER for f, d in fields.items()
           for rid in d["check"].index[d["check"]["class"] == cls]]
n_cards_row = 4
n_rows = int(np.ceil(len(flagged) / n_cards_row))
fig, axs = plt.subplots(n_rows, 2 * n_cards_row, figsize=(3.3 * 2 * n_cards_row, 3.7 * n_rows), squeeze=False)
for ax in axs.ravel():
    ax.axis("off")
for k, (f, rid) in enumerate(flagged):
    d = fields[f]
    r = d["check"].loc[rid]
    ext = window_extent(d["win"])
    c = np.vstack(d["rois"][rid]).mean(0)
    a2p, aem = axs[k // n_cards_row, 2 * (k % n_cards_row)], axs[k // n_cards_row, 2 * (k % n_cards_row) + 1]
    rc = np.round(im.apply_affine(im.invert_affine(window_affine(d["win"])), c[None])[0]).astype(int)
    h = int(CROP_HALF_UM / RES)
    lo, hi = np.nanpercentile(d["ogb"][max(rc[0] - h, 0):rc[0] + h, max(rc[1] - h, 0):rc[1] + h], [1, 99.5])
    a2p.imshow(d["ogb"], cmap="gray", extent=ext, vmin=lo, vmax=hi)  # contrast per crop
    aem.imshow(d["em01"], cmap="gray", extent=ext)
    for ax in (a2p, aem):
        for xy in d["rois"][rid]:
            ax.plot(*xy.T, c=CLASS_COLORS[r["class"]], lw=1.5)
        ax.set_xlim(c[0] - CROP_HALF_UM, c[0] + CROP_HALF_UM)
        ax.set_ylim(c[1] + CROP_HALF_UM, c[1] - CROP_HALF_UM)
    alt = r["hungarian_nuc"] if r["hungarian_nuc"] is not None and r["hungarian_agrees"] is False else r["alt_nuc"]
    for nuc_xyz, col in [(r["assigned_nuc"], SOMA_COLOR), (alt, "red")]:
        if nuc_xyz is None:
            continue
        cell = d["cells"][rid] if col == SOMA_COLOR else em_cell(d, nuc_xyz)
        draw_cell(aem, cell, color=col, nuc_color=col, lw=1.2, fill_alpha=0.15, ls="-" if col == SOMA_COLOR else "--")
        aem.plot(*nuc_xyz[:2], "+", c=col, ms=12, mew=2)
    z_roi = np.r_[c, 1] @ d["plane"]
    txt = f"{f} ROI {rid} ({r['sheet_index']}): {r['class']}"
    if r["assigned_nuc"] is not None:
        txt += (f"\nassigned: d {r['d_assigned_um']:.1f} um, dz {r['assigned_nuc'][2] - z_roi:+.1f} um, "
                f"p {r['p_assigned']:.2f}")
    if alt is not None:
        txt += f"\nalt: d {np.linalg.norm(alt[:2] - c):.1f} um, dz {alt[2] - z_roi:+.1f} um"
    a2p.set_title(txt, fontsize=8, loc="left")
plt.tight_layout()
savefig("03_flagged_rois.png", dpi=110)


# %% [markdown]
# Image-based residual per field (`04_image_residual.png`): correlation of
# the 2p image with the EM nucleus map over shifts; the cross marks zero shift.

# %%
fig, axs = plt.subplots(1, len(fields), figsize=(4.2 * len(fields), 4))
s_um = MAX_SHIFT_PX * POOL * RES
for ax, (f, d) in zip(axs, fields.items()):
    h = ax.imshow(d["shift_scores"], extent=[-s_um, s_um, s_um, -s_um], cmap="magma")
    ax.plot(0, 0, "c+", ms=12, mew=1.5)
    ax.plot(*d["resid_shift"], "o", mfc="none", c="w", ms=10)
    ax.set_title(f"{f}: peak at ({d['resid_shift'][0]:+.2f}, {d['resid_shift'][1]:+.2f}) um", fontsize=10)
    ax.set_xlabel("EM nucleus shift x (um)")
    plt.colorbar(h, ax=ax, shrink=0.8, label="r")
axs[0].set_ylabel("EM nucleus shift y (um)")
plt.tight_layout()
savefig("04_image_residual.png")


# %% [markdown]
# ## Export for eyewire2-figures
#
# Everything `eyewire2-figures/notebooks/plot_em_2p_mapping.ipynb` needs, precomputed, so the figure
# notebook only loads and plots. Written to `<data-2p>/em_2p_field_overlays/`, per field:
#
# - `<field>.npz`: `em` (uint8, EM at the focal plane, 0 = no data, `EM_DS * 16` nm/px) and, on a 2x
#   coarser grid with the same extent, `ogb` (OGB-1, log scale 0-1) and `sr101` (SR101 with the OGB-1
#   crosstalk regressed out, in robust SDs of the background), both float16 and NaN outside the scan.
# - `fields.json`: per field the image extents (EM um: x0, x1, y1, y0), the 2p field outline, and per ROI
#   its outline, its match class (`roi_match_check.csv`) and the outlines of the matched EM cell
#   (cell segment piece around the nucleus at the focal plane, and the nucleus).
#
# SR101: about half of the OGB-1 signal leaks into the SR101 channel (F4 is almost only leak), so a linear
# fit SR101 ~ OGB-1 (raw HR scan) is subtracted.

# %%
import json

EXPORT_DIR = os.path.join(data_loader.DATA_2P, "em_2p_field_overlays")
os.makedirs(EXPORT_DIR, exist_ok=True)
TWO_P_DS = 2  # 2p grid: 2 * EM_DS


def remove_crosstalk(sr, ogb):
    """SR101 minus its linear fit on OGB-1, in units of the robust SD of the residual."""
    a, b = np.polyfit(ogb.ravel().astype(float), sr.ravel().astype(float), 1)
    res = sr - (a * ogb + b)
    res = res - np.median(res)
    return res / (1.4826 * np.median(np.abs(res))), a


POLY_TOL_UM = 0.05  # outline simplification (Douglas-Peucker tolerance)


def poly(xy):
    from skimage.measure import approximate_polygon
    return np.round(approximate_polygon(np.asarray(xy), POLY_TOL_UM), 2).tolist()


meta = {}
for f, d in fields.items():
    sr, slope = remove_crosstalk(d["hr"].images[SR101], d["hr"].images[OGB])
    A_win = window_affine(d["win"])
    r0, r1, c0, c1 = d["win"]
    shape2 = ((r1 - r0) // TWO_P_DS, (c1 - c0) // TWO_P_DS)
    A_win2 = im.frame_affine(((c0 + TWO_P_DS / 2) * RES, (r0 + TWO_P_DS / 2) * RES), RES * TWO_P_DS)
    A_2p = im.compose_affines(d["A_em"], d["A_hr"])
    ogb = im.warp_into_frame(log_scaled(d["hr"].images[OGB]), A_2p, A_win2, shape2)
    sr = im.warp_into_frame(sr, A_2p, A_win2, shape2)
    em = np.where(np.isfinite(d["em01"]), 1 + np.round(d["em01"] * 254), 0).astype(np.uint8)
    np.savez_compressed(os.path.join(EXPORT_DIR, f"{f}.npz"), em=em, ogb=ogb.astype(np.float16),
                        sr101=sr.astype(np.float16))
    ext = window_extent(d["win"])
    meta[f] = {
        "em_extent_um": [float(v) for v in ext],
        "two_p_extent_um": [float(c0 * RES), float(c0 * RES + shape2[1] * TWO_P_DS * RES),
                            float(r0 * RES + shape2[0] * TWO_P_DS * RES), float(r0 * RES)],
        "field_outline_um": poly(d["outline"]),
        "sr101_crosstalk_slope": float(slope),
        "rois": {str(rid): {"class": d["check"].loc[rid, "class"],
                            "outline": [poly(xy) for xy in d["rois"][rid]],
                            "cell": [poly(xy) for xy in d["cells"][rid]["soma"]] if rid in d["cells"] else [],
                            "nucleus": [poly(xy) for xy in d["cells"][rid]["nucleus"]] if rid in d["cells"] else []}
                 for rid in d["check"].index},
    }
    print(f"{f}: SR101 crosstalk slope {slope:.3f}")
with open(os.path.join(EXPORT_DIR, "fields.json"), "w") as fh:
    json.dump({"note": "written by eyewire2-functional-analysis scripts/preprocessing/em_2p_registration/"
                       "field-overlays.py; coordinates in EM um (x, y), extents as (x0, x1, y1, y0)",
               "em_px_um": float(RES), "fields": meta}, fh)
print(f"wrote {EXPORT_DIR}")
