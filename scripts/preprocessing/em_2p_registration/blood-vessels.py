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
# # Blood vessels: 2p vs EM
#
# How well do blood vessels line up between the 2p recordings and the EM
# volume under the current 2p <-> EM registration (`em-2p-mapping.py`,
# fit on matched somata only)? Vessels are an independent check: they
# were not used in the fit and they span the whole volume.
#
# - **2p**: the SR101 channel (ch1) of the 29 wide-field `M1_RR_Vessels_*`
#   scans (zoom 0.15, ~0.93 um/px, ~400 um grid) and of the 5 high-res
#   `M1_RR_GCL*_HR` scans (zoom 0.76), placed by their stage position in the
#   retinal frame of `df_rois` (see `image_mosaics`).
# - **EM**: a 0.512 um/px mosaic of the nuc-finder GCL tile slices (`zp050`)
#   as background, plus the vessel segments (`VESSEL_ID_FILES`) as
#   (a) masks from the tile seg slices `zp022/zp050/zp078` and
#   (b) their L2-cache points (3-D, ~8 um spacing).
#
# Everything is drawn in the EM frame (um), 2p mapped in with the stored
# registration (`em_2p_registration.yaml`; global for the vessel scans,
# global + per-field for the high-res fields). Nothing here changes the
# registration; the residuals below only measure how far off it is.
#
# Expensive inputs (EM mosaic, vessel masks, L2 points) are cached in
# `<workspace>/data/blood-vessels/derived/` (vessel caches are keyed by the
# ID set). Figures go to `./figures/blood_vessels/`.

# %%
import glob
import hashlib
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from caveclient import CAVEclient
from scipy import ndimage
from skimage.feature import match_template
from skimage.draw import line as draw_line
from skimage.transform import rescale, rotate

from eyewire2_functional_analysis import data_loader, image_mosaics as im, registration
from eyewire2_functional_analysis.paths import PROJECT_ROOT

# %%
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures", "blood_vessels")
os.makedirs(FIG_DIR, exist_ok=True)

WORKSPACE = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
RAW_2P_DIR = os.path.join(WORKSPACE, "data", "2p-data-franke", "20181011", "2")
VESSEL_DIR = os.path.join(WORKSPACE, "data", "blood-vessels")
DERIVED_DIR = os.path.join(VESSEL_DIR, "derived")
os.makedirs(DERIVED_DIR, exist_ok=True)


def nuc_finder_output():
    """`data.nuc_finder_output` of the workspace-level config.yaml (shared with eyewire2-nuc-finder)."""
    with open(os.path.join(WORKSPACE, "config.yaml")) as f:
        return yaml.safe_load(f)["data"]["nuc_finder_output"]


EM_TILES_DIR = os.path.join(nuc_finder_output(), "GCL", "tiles")
REG_FILE = os.path.join(data_loader.DATA_REGISTRATION, data_loader.EM_2P_REGISTRATION_FILE)
DATASTACK_NAME = "stroeh_mouse_retina"

# Union of vessel root-ID lists. v2 is the complete list; v1 holds proofread
# pieces of one capillary. IDs are used as listed, not updated to the latest
# roots: roots are immutable, so their L2 geometry is that of the vessel
# piece as listed, and the tile seg slices hold the IDs of their download day.
VESSEL_ID_FILES = ["seg-ids-v2.txt", "seg-ids.txt"]

EM_DS = 32  # EM mosaic downsampling: 32 * 16 nm = 0.512 um/px
EM_Z_BACKGROUND = "zp050"  # median GCL soma depth slice
# GCL slices (10-90th percentile of GCL soma depth) masked for vessels. Slices
# of any download date are used: a listed root ID found in a slice is that
# same object (roots are immutable); older slices can only miss vessels that
# were edited since.
VESSEL_SEG_Z = ["zp010", "zp022", "zp050", "zp078", "zp090"]

SR101 = 1  # 2p channel showing the vessels (ch0: OGB-1)
BG_SIGMA_PX = 30  # background subtraction for the 2p SR101 images (vessel scans)

RES_FIT = 1.024  # um/px of the residual search (EM mask pooled 2x)
SCAN_SEARCH_UM = 40  # +- translation searched per vessel scan (stage errors reach ~35 um)
FIELD_SEARCH_UM = 15  # +- translation searched per HR field
ANGLES_DEG = np.arange(-6, 6.1, 1.0)  # rotations searched (about the scan centre)
MIN_MASK_UM2 = 400  # skip scans with less EM vessel mask than this inside their footprint
SUPERFICIAL_DEPTH_UM = (-20, 15)  # EM z - GCL zp050 z band of the superficial plexus (see 02_em_vessels)
PEAK_LONG_MAX_UM = 8  # score peaks longer than this (SD) only constrain the offset across one vessel

FIELDS = [f"GCL{i}" for i in range(5)]


def savefig(name, dpi=150):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"wrote {path}")


def to_rgb(gray=None, magenta=None, green=None):
    """Compose [0, 1] images: gray background, magenta / green overlays (NaN -> 0)."""
    shape = next(x.shape for x in (gray, magenta, green) if x is not None)
    out = np.zeros(shape + (3,), np.float32)
    if gray is not None:
        out += np.nan_to_num(gray)[..., None] * 0.8
    if magenta is not None:
        m = np.nan_to_num(magenta)
        out[..., 0] += m
        out[..., 2] += m
    if green is not None:
        out[..., 1] += np.nan_to_num(green)
    return np.clip(out, 0, 1)


def scale01(img, lo_pct=1, hi_pct=99.5):
    lo, hi = np.nanpercentile(img, [lo_pct, hi_pct])
    return np.clip((img - lo) / (hi - lo), 0, 1)


def rotation_about(centre, angle_deg):
    """2x3 affine rotating EM coordinates by `angle_deg` about `centre`
    (positive = clockwise as displayed, x right / y down)."""
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.column_stack([R, centre - R @ centre])


# %% [markdown]
# ## 2p scans
#
# The .ini gives the optic disc position and retina orientation; each scan's
# header gives its stage position and zoom. Placement follows djimaging's
# ROI-position convention, which reproduces `df_rois` positions exactly
# (checked on the field ROI masks), so scans land in the same frame the
# registration was fit in.

# %%
prep = im.read_preparation(glob.glob(os.path.join(RAW_2P_DIR, "*.ini"))[0])
print(prep)


def scan_number(path):
    return int(os.path.splitext(path)[0].rsplit("_", 1)[1])


vessel_scans = [im.load_scan(p, prep) for p in
                sorted(glob.glob(os.path.join(RAW_2P_DIR, "Raw", "M1_RR_Vessels_*.smp")), key=scan_number)]
hr_scans = {f: im.load_scan(os.path.join(RAW_2P_DIR, "Raw", f"M1_RR_{f}_HR.smp"), prep) for f in FIELDS}
print(f"{len(vessel_scans)} vessel scans ({vessel_scans[0].pixel_size_um:.3f} um/px), "
      f"{len(hr_scans)} HR scans ({hr_scans['GCL0'].pixel_size_um:.3f} um/px)")

# %% [markdown]
# ### Placement check: high-res fields inside the vessel scans
#
# Each HR field (zoom 0.76) is template-matched inside the vessel scan that
# contains it, at the nominal pixel-size ratio and over small rotations. If
# pixel sizes, in-scan orientation and stage positions are consistent, it is
# found where the stage coordinates put it, unrotated. ch0 (OGB-1 somata)
# is the reliable channel; SR101 vessels are line-like and match ambiguously.

# %%
def locate_hr_in_vessel_scan(hr, vs, ch, angles_deg=ANGLES_DEG):
    tpl0 = rescale(im.normalize_image(hr.images[ch], 100 if ch == SR101 else None),
                   hr.pixel_size_um / vs.pixel_size_um, anti_aliasing=True)
    big = im.normalize_image(vs.images[ch], 20 if ch == SR101 else None)
    best = (-np.inf, None, None)
    for ang in angles_deg:
        tpl = rotate(tpl0, ang, mode="reflect")[8:-8, 8:-8]  # crop the rotated corners
        r = match_template(big, tpl)
        if r.max() > best[0]:
            i = np.unravel_index(np.argmax(r), r.shape)
            best = (float(r.max()), np.array(i) + np.array(tpl.shape) / 2 - 0.5, float(ang))
    return best


placement = []
for f, hr in hr_scans.items():
    centre_retina = im.apply_affine(hr.affine, [np.array(hr.shape) / 2])[0]
    for vs in vessel_scans:
        pred = im.apply_affine(im.invert_affine(vs.affine), [centre_retina])[0]  # HR centre in vessel-scan px
        if not np.all((pred > 60) & (pred < np.array(vs.shape) - 60)):
            continue
        for ch in (0, SR101):
            ncc, found, ang = locate_hr_in_vessel_scan(hr, vs, ch)
            placement.append({"field": f, "vessel_scan": vs.name, "ch": ch, "ncc": round(ncc, 2),
                              "offset_um": np.round((found - pred) * vs.pixel_size_um, 1), "rotation_deg": ang,
                              "dz_um": round(vs.stage_xyz_um[2] - hr.stage_xyz_um[2], 1)})
print(pd.DataFrame(placement).to_string())

# %% [markdown]
# ## EM mosaic and registration

# %%
reg = registration.load_registration(REG_FILE)
A_em_to_2p = im.registration_affine(reg, "em_to_2p")
A_2p_to_em = im.registration_affine(reg, "2p_to_em")
A_2p_to_em_field = {f: im.registration_affine(reg, "2p_to_em", field=f) for f in FIELDS}

em_mosaic_file = os.path.join(DERIVED_DIR, f"em_gcl_mosaic_{EM_Z_BACKGROUND}_ds{EM_DS}.npz")
if not os.path.exists(em_mosaic_file):
    em_mosaic, A_em = im.load_em_mosaic(im.list_em_tiles(EM_TILES_DIR), EM_Z_BACKGROUND, ds=EM_DS, n_workers=12)
    np.savez_compressed(em_mosaic_file, mosaic=em_mosaic, affine=A_em)
z = np.load(em_mosaic_file)
em_mosaic, A_em = z["mosaic"], z["affine"]
res_em = A_em[0, 1]
em_shape = em_mosaic.shape
em_ext = [0, em_shape[1] * res_em, em_shape[0] * res_em, 0]
has_em = np.nan_to_num(em_mosaic) > 2  # empty tiles are all-zero
ex = (np.flatnonzero(has_em.any(0)).max() + 1) * res_em
ey = (np.flatnonzero(has_em.any(1)).max() + 1) * res_em
em_gray = scale01(np.where(has_em, em_mosaic, np.nan))
print(f"EM mosaic {em_shape} at {res_em:.3f} um/px, data up to (x, y) = ({ex:.0f}, {ey:.0f}) um")
em_outline = np.array([[0, 0], [ex, 0], [ex, ey], [0, ey], [0, 0]])

# %% [markdown]
# ### 2p vessel mosaic in the retinal frame
#
# Scans are feather-blended. Neighbouring scans overlap by ~77 um but were
# focused at different depths (stage z differs by up to ~25 um, following
# the retina's tilt), so the overlaps often show different capillaries;
# continuity of the large vessels across scan borders is the stitching
# check.

# %%
vessel_imgs = [im.normalize_image(s.images[SR101], BG_SIGMA_PX) for s in vessel_scans]

res_2p = 1.0
corners = np.vstack([s.outline_retina() for s in vessel_scans])
(u0, v0), (u1, v1) = corners.min(0), corners.max(0)
F_2p = im.frame_affine((u0, v0), res_2p)
shape_2p = (int(np.ceil((v1 - v0) / res_2p)), int(np.ceil((u1 - u0) / res_2p)))
mosaic_2p = im.mosaic_into_frame(vessel_imgs, [s.affine for s in vessel_scans], F_2p, shape_2p)

fig, ax = plt.subplots(figsize=(14, 12))
ax.imshow(np.clip(mosaic_2p, 0, 1.2), cmap="gray", extent=[u0, u0 + shape_2p[1] * res_2p, v0 + shape_2p[0] * res_2p, v0])
for s in vessel_scans:
    o = s.outline_retina()
    ax.plot(o[:, 0], o[:, 1], lw=0.5, c="y")
    ax.text(*o[:4].mean(0), s.name.rsplit("_", 1)[1], color="y", fontsize=8, ha="center")
for f, s in hr_scans.items():
    o = s.outline_retina()
    ax.plot(o[:, 0], o[:, 1], lw=1, c="c")
    ax.text(*o[0], f, color="c", fontsize=8)
ax.plot(*im.apply_affine(A_em_to_2p, em_outline).T, "--", c="orange", lw=1.5, label="EM volume (em_to_2p, global)")
ax.plot(0, 0, "r+", ms=15, label="optic disc")
ax.legend(loc="lower left")
ax.set_xlabel("temporal-nasal (um)")
ax.set_ylabel("ventral-dorsal (um)")
ax.set_title("2p SR101 (blood vessels), M1_RR_Vessels_* scans placed by stage position")
savefig("01_2p_vessel_mosaic.png")

# %% [markdown]
# ## EM vessels
#
# L2-cache points of every listed vessel root (3-D), and masks of the same
# roots in the tile seg slices (GCL depth only).

# %%
def read_ids(path):
    return [int(s) for s in re.findall(r"\d{15,}", open(path).read())]


id_lists = {f: read_ids(os.path.join(VESSEL_DIR, f)) for f in VESSEL_ID_FILES}
vessel_ids = sorted(set().union(*id_lists.values()))
ID_TAG = f"{len(vessel_ids)}ids_{hashlib.md5(','.join(map(str, vessel_ids)).encode()).hexdigest()[:8]}"
print({f: len(v) for f, v in id_lists.items()}, f"-> {len(vessel_ids)} vessel IDs ({ID_TAG})")

l2_file = os.path.join(DERIVED_DIR, f"vessel_l2_points_{ID_TAG}.npz")
if not os.path.exists(l2_file):
    client = CAVEclient(datastack_name=DATASTACK_NAME)
    print(f"{int(np.sum(client.chunkedgraph.is_latest_roots(vessel_ids)))} / {len(vessel_ids)} IDs are latest roots")
    roots, l2_ids = [], []
    for rid in vessel_ids:
        leaves = [int(x) for x in client.chunkedgraph.get_leaves(rid, stop_layer=2)]
        roots += [rid] * len(leaves)
        l2_ids += leaves
    xyz, size = np.full((len(l2_ids), 3), np.nan), np.full(len(l2_ids), np.nan)
    for i in range(0, len(l2_ids), 2000):
        attrs = client.l2cache.get_l2data(l2_ids[i:i + 2000], attributes=["rep_coord_nm", "size_nm3"])
        for j, k in enumerate(l2_ids[i:i + 2000]):
            v = attrs.get(str(k), {})
            if "rep_coord_nm" in v:
                xyz[i + j], size[i + j] = np.asarray(v["rep_coord_nm"]) / 1000, v["size_nm3"] / 1e9
    ok = np.isfinite(xyz[:, 0])
    np.savez(l2_file, root=np.array(roots, np.int64)[ok], l2=np.array(l2_ids, np.int64)[ok],
             xyz_um=xyz[ok], size_um3=size[ok])
l2 = np.load(l2_file)
# A listed old root and a later listed root can share unchanged L2 chunks: keep each L2 once.
l2_ids, first = np.unique(l2["l2"], return_index=True)
l2_xyz, l2_size = l2["xyz_um"][first], l2["size_um3"][first]
print(f"{len(l2_ids)} unique L2 points ({len(l2['l2'])} listed) from {len(np.unique(l2['root']))} roots, "
      f"{l2_size.sum():.0f} um^3")

mask_file = os.path.join(DERIVED_DIR, f"vessel_seg_masks_ds{EM_DS}_{ID_TAG}_{'-'.join(VESSEL_SEG_Z)}.npz")
if not os.path.exists(mask_file):
    masks, _, found = im.load_seg_mask_mosaic(im.list_em_tiles(EM_TILES_DIR), vessel_ids, VESSEL_SEG_Z, ds=EM_DS,
                                              n_workers=8)
    np.savez_compressed(mask_file, found_ids=np.array(sorted(found), np.int64), **masks)
z = np.load(mask_file)
vessel_mask = np.any([z[zn] for zn in VESSEL_SEG_Z], axis=0)
print(f"{len(z['found_ids'])} / {len(vessel_ids)} vessel IDs occur in the tile seg slices; "
      f"mask area {vessel_mask.sum() * res_em ** 2:.0f} um^2 "
      f"({', '.join(f'{zn}: {z[zn].sum() * res_em ** 2:.0f}' for zn in VESSEL_SEG_Z)})")

# %% [markdown]
# Depth of the L2 points relative to the GCL: EM z minus the `zp050` slice
# z (median GCL soma depth) of the tile they fall in. The 2p vessel scans
# image single planes near the GCL, so vessels far from it (deeper plexus)
# should have no 2p counterpart in these scans.

# %%
em_tiles = im.list_em_tiles(EM_TILES_DIR)
gcl_z_um = {(t.row, t.col): t.slices["zp050"] * im.EM_VOXEL_NM[2] / 1000 for t in em_tiles if "zp050" in t.slices}
vox_um = im.EM_VOXEL_NM[0] / 1000
tile_rc = np.floor(l2_xyz[:, [1, 0]] / vox_um / im.EM_TILE_STEP).astype(int)
l2_depth = l2_xyz[:, 2] - np.array([gcl_z_um.get(tuple(rc), np.nan) for rc in tile_rc])

fig, axs = plt.subplots(1, 3, figsize=(30, 10), gridspec_kw={"width_ratios": [1, 1, 0.6]})
axs[0].imshow(em_gray, cmap="gray", alpha=0.5, extent=em_ext)
order = np.argsort(-np.abs(np.nan_to_num(l2_depth)))
sc = axs[0].scatter(*l2_xyz[order, :2].T, s=np.clip(l2_size[order] / 20, 1, 30), c=l2_depth[order],
                    cmap="coolwarm", vmin=-30, vmax=30)
plt.colorbar(sc, ax=axs[0], shrink=0.7, label="EM z - GCL zp050 z (um)")
axs[0].set_title("vessel L2 points (size ~ volume), colour: depth relative to the GCL")
axs[1].imshow(to_rgb(gray=em_gray, green=vessel_mask), extent=em_ext)
axs[1].set_title(f"vessel masks in the tile seg slices ({', '.join(VESSEL_SEG_Z)})")
for ax in axs[:2]:
    ax.set_xlim(0, ex)
    ax.set_ylim(ey, 0)
    ax.set_xlabel("EM x (um)")
    ax.set_ylabel("EM y (um)")
ok = np.isfinite(l2_depth)
axs[2].hist(l2_depth[ok], bins=np.arange(-60, 61, 2), weights=l2_size[ok], orientation="horizontal", color="0.4")
axs[2].invert_yaxis()
for d in SUPERFICIAL_DEPTH_UM:
    axs[2].axhline(d, c="g", ls="--")
axs[2].set_ylabel("EM z - GCL zp050 z (um)")
axs[2].set_xlabel("vessel volume (um^3)")
axs[2].set_title("vessel volume by depth (green: superficial plexus band)")
savefig("02_em_vessels.png")

# %% [markdown]
# ### Vessel centrelines from the L2 graph
#
# The tile slices only show vessels where they cross a slice. The L2 chunk
# graph (L2 points joined by edges) gives the whole vessel tree in 3-D; its
# superficial-plexus part (`SUPERFICIAL_DEPTH_UM` around the GCL) is what
# the 2p scans, focused near the GCL, can see. L2 points sit somewhere in
# their ~8 um chunk of the vessel, so the polylines follow the vessels to
# within about a vessel radius.

# %%
graph_file = os.path.join(DERIVED_DIR, f"vessel_l2_graph_{ID_TAG}.npz")
if not os.path.exists(graph_file):
    client = CAVEclient(datastack_name=DATASTACK_NAME)
    edge_list = [np.asarray(client.chunkedgraph.level2_chunk_graph(rid), np.int64).reshape(-1, 2) for rid in vessel_ids]
    np.savez(graph_file, edges=np.vstack(edge_list))
edge_idx = pd.Index(l2_ids).get_indexer(np.load(graph_file)["edges"].ravel()).reshape(-1, 2)
edge_idx = edge_idx[(edge_idx >= 0).all(1)]
print(f"{len(edge_idx)} L2 edges")


def draw_centrelines(depth_band, res, shape):
    """Boolean image (pixel centres at (i + 0.5) * res um) of the L2-graph polylines whose both
    ends lie in `depth_band` (EM z - GCL zp050 z, um), plus isolated L2 points in the band."""
    in_band = (l2_depth >= depth_band[0]) & (l2_depth <= depth_band[1])
    rc = np.round(l2_xyz[:, [1, 0]] / res - 0.5).astype(int)
    out = np.zeros(shape, bool)
    e = edge_idx[in_band[edge_idx].all(1)]
    for a, b in e:
        rr, cc = draw_line(*rc[a], *rc[b])
        ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        out[rr[ok], cc[ok]] = True
    lone = in_band & ~np.isin(np.arange(len(l2_xyz)), e.ravel())
    ok = lone & (rc[:, 0] >= 0) & (rc[:, 0] < shape[0]) & (rc[:, 1] >= 0) & (rc[:, 1] < shape[1])
    out[rc[ok, 0], rc[ok, 1]] = True
    return out


superficial_em = ndimage.binary_dilation(draw_centrelines(SUPERFICIAL_DEPTH_UM, res_em, em_shape), iterations=3)
deep_em = ndimage.binary_dilation(draw_centrelines((SUPERFICIAL_DEPTH_UM[1], np.inf), res_em, em_shape), iterations=3)

# %% [markdown]
# ## 2p mapped into the EM frame
#
# Vessel scans with the global `2p_to_em` registration; HR fields with
# global + per-field. Left: vessels only (EM superficial-plexus centrelines
# green, deep-plexus centrelines dim blue, 2p SR101 magenta, overlap white).
# Right: on the EM GCL slice with the tile seg-slice vessel masks (green).

# %%
sr101_em = im.mosaic_into_frame(vessel_imgs, [im.compose_affines(A_2p_to_em, s.affine) for s in vessel_scans],
                                A_em, em_shape)
hr_imgs = {f: im.normalize_image(s.images[SR101], 100) for f, s in hr_scans.items()}
hr_em = {}
for f, s in hr_scans.items():
    hr_em[f] = {
        "sr101": im.warp_into_frame(hr_imgs[f], im.compose_affines(A_2p_to_em_field[f], s.affine), A_em, em_shape),
        "outline": im.apply_affine(A_2p_to_em_field[f], s.outline_retina()),
    }

df_map = pd.read_csv(os.path.join(data_loader.DATA_SS, data_loader.MAP_SHEET))
nuc_um = (df_map["Nuc Coords"].str.split(",", expand=True).apply(pd.to_numeric, errors="coerce").to_numpy()
          * np.array(im.EM_VOXEL_NM) / 1000)

# %%
fig, axs = plt.subplots(1, 2, figsize=(32, 16))
sr_vis = np.clip(sr101_em, 0, 1)
rgb = to_rgb(magenta=sr_vis, green=superficial_em * 0.9)
rgb[..., 2] = np.clip(rgb[..., 2] + deep_em * 0.35, 0, 1)
axs[0].imshow(rgb, extent=em_ext)
axs[1].imshow(to_rgb(gray=em_gray, magenta=sr_vis, green=vessel_mask * 0.6), extent=em_ext)
for ax in axs:
    for f, d in hr_em.items():
        ax.plot(*d["outline"].T, c="c", lw=1)
        ax.text(*d["outline"][0], f, color="c")
    for s in vessel_scans:
        o = im.apply_affine(A_2p_to_em, s.outline_retina())
        ax.plot(*o.T, c="y", lw=0.5, alpha=0.6)
        c = o[:4].mean(0)
        if 0 < c[0] < ex and 0 < c[1] < ey:
            ax.text(*c, s.name.rsplit("_", 1)[1], color="y", fontsize=10, alpha=0.8)
    ax.set_xlim(0, ex)
    ax.set_ylim(ey, 0)
    ax.set_xlabel("EM x (um)")
    ax.set_ylabel("EM y (um)")
axs[0].set_title("EM superficial-plexus centrelines (green; deep plexus dim blue) vs 2p SR101 "
                 "(magenta, global 2p_to_em); yellow: vessel scans")
axs[1].set_title("on the EM GCL slice, with the tile seg-slice vessel masks (green)")
savefig("03_overlay_em_frame.png", dpi=110)

# %% [markdown]
# ## Residuals per vessel scan and per HR field
#
# Each vessel scan is a rigid image, but its stage position is only accurate
# to ~10-35 um, so the residual is measured per scan: the rotation (about the
# scan centre) and translation of the 2p image that best put its SR101 on
# the EM vessel mask, scored by the mean z-scored SR101 under the mask. The
# same for each HR field under its per-field registration.
#
# The EM reference is the superficial-plexus centrelines from the L2 graph
# (thin lines, so vessels count by length, not area), and the z-scored
# SR101 is clipped at `Z_CLIP`, so the one large vessel does not outweigh
# all capillaries.
#
# `dx, dy` / `rot` are the correction to apply to the 2p image (after
# rotating by `rot`, positive = clockwise as displayed). Scores are in SD of
# the 2p image; `score_0` is the score as registered. `peak_long` /
# `peak_short` are the extents (SD, um) of the score peak: a long peak means
# the offset is only constrained across one dominant vessel, not along it.

# %%
Z_CLIP = 3.0
pool = 2
n0, n1 = em_shape[0] // pool, em_shape[1] // pool
mask_fit = ndimage.binary_dilation(draw_centrelines(SUPERFICIAL_DEPTH_UM, RES_FIT, (n0, n1)), iterations=1)
assert np.isclose(res_em * pool, RES_FIT)


def shift_scores(mask, img, max_shift_px, min_coverage=0.3):
    """Mean z-scored (clipped) `img` under `mask` translated by (dy, dx), |dy|, |dx| <= max_shift_px.

    `img` is NaN where it has no data; each shift is scored over the mask
    pixels that land on data (NaN if fewer than `min_coverage` of the mask
    pixels that are on data at zero shift).
    """
    valid = np.isfinite(img)
    z = np.where(valid, np.clip((img - np.nanmean(img)) / np.nanstd(img), -Z_CLIP, Z_CLIP), 0.0)
    mask_f = np.conj(np.fft.fft2(mask.astype(float)))
    num = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(z) * mask_f)))
    den = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(valid.astype(float)) * mask_f)))
    c0, c1 = np.array(num.shape) // 2
    sl = (slice(c0 - max_shift_px, c0 + max_shift_px + 1), slice(c1 - max_shift_px, c1 + max_shift_px + 1))
    num, den = num[sl], den[sl]
    return np.where(den > min_coverage * den[max_shift_px, max_shift_px], num / np.maximum(den, 1), np.nan)


def peak_extent(scores, frac=0.8):
    """SDs (um) along the long / short axis of the shifts scoring within `frac` of the peak above the median."""
    med, top = np.nanmedian(scores), np.nanmax(scores)
    pts = np.argwhere(np.nan_to_num(scores, nan=-np.inf) >= med + frac * (top - med)) * RES_FIT
    if len(pts) < 3:
        return RES_FIT, RES_FIT
    ev = np.sqrt(np.clip(np.linalg.eigvalsh(np.cov(pts.T)), 0, None))
    return float(ev[-1]), float(ev[0])


def rigid_residual(img, A_img_to_em, max_shift_um, angles_deg=ANGLES_DEG):
    """Best rotation + translation of a placed 2p image onto the EM vessel mask (see above)."""
    n_r, n_c = img.shape
    pix_corners = np.array([[0, 0], [0, n_c - 1], [n_r - 1, 0], [n_r - 1, n_c - 1]])
    corners = im.apply_affine(A_img_to_em, pix_corners)
    centre = corners.mean(0)
    margin = max_shift_um + 0.1 * np.ptp(corners[:, 0])
    lo = np.clip(corners.min(0) - margin, 0, None)
    hi = np.minimum(corners.max(0) + margin, [n1 * RES_FIT, n0 * RES_FIT])
    r0, c0 = int(lo[1] / RES_FIT), int(lo[0] / RES_FIT)
    r1, c1 = int(hi[1] / RES_FIT), int(hi[0] / RES_FIT)
    if r1 - r0 < 2 * max_shift_um / RES_FIT or c1 - c0 < 2 * max_shift_um / RES_FIT:
        return None  # (almost) outside the EM volume
    mask = mask_fit[r0:r1, c0:c1]
    F_crop = im.frame_affine(((c0 + 0.5) * RES_FIT, (r0 + 0.5) * RES_FIT), RES_FIT)
    on_img = np.isfinite(im.warp_into_frame(img, A_img_to_em, F_crop, mask.shape))
    mask_area = (mask & on_img).sum() * RES_FIT ** 2
    if mask_area < MIN_MASK_UM2:
        return None
    max_px = int(max_shift_um / RES_FIT)
    best = None
    for ang in angles_deg:
        A = im.compose_affines(rotation_about(centre, ang), A_img_to_em)
        scores = shift_scores(mask, im.warp_into_frame(img, A, F_crop, mask.shape), max_px)
        if ang == 0:
            score0 = scores[max_px, max_px]
        i = np.nanargmax(scores)
        if best is None or scores.flat[i] > best["score"]:
            iy, ix = np.unravel_index(i, scores.shape)
            best = {"rot_deg": float(ang), "score": float(scores.flat[i]), "scores": scores,
                    "dx": -(ix - max_px) * RES_FIT, "dy": -(iy - max_px) * RES_FIT}
    best["peak_long"], best["peak_short"] = peak_extent(best["scores"])
    best.update(score_0=float(score0), mask_um2=float(mask_area), centre=centre,
                crop=(slice(r0, r1), slice(c0, c1)), F_crop=F_crop,
                at_edge=bool(max(abs(best["dx"]), abs(best["dy"])) >= max_px * RES_FIT - RES_FIT))
    return best


def corrected_affine(res, A_img_to_em):
    return im.compose_affines(np.array([[1, 0, res["dx"]], [0, 1, res["dy"]]], float),
                              im.compose_affines(rotation_about(res["centre"], res["rot_deg"]), A_img_to_em))


residuals = {}
for s, img in zip(vessel_scans, vessel_imgs):
    r = rigid_residual(img, im.compose_affines(A_2p_to_em, s.affine), SCAN_SEARCH_UM)
    if r is not None:
        residuals[("scan", s.name.rsplit("_", 1)[1])] = dict(r, img=img, A=im.compose_affines(A_2p_to_em, s.affine))
for f, s in hr_scans.items():
    img = ndimage.gaussian_filter(hr_imgs[f], 0.4 * RES_FIT / s.pixel_size_um)  # anti-alias before resampling
    A = im.compose_affines(A_2p_to_em_field[f], s.affine)
    r = rigid_residual(img, A, FIELD_SEARCH_UM)
    if r is not None:
        residuals[("field", f)] = dict(r, img=img, A=A)

df_res = pd.DataFrame([{"kind": k, "name": n, "x_um": r["centre"][0], "y_um": r["centre"][1],
                        "mask_um2": r["mask_um2"], "score_0": r["score_0"], "score": r["score"],
                        "dx": r["dx"], "dy": r["dy"], "shift_um": np.hypot(r["dx"], r["dy"]),
                        "rot_deg": r["rot_deg"], "peak_long": r["peak_long"], "peak_short": r["peak_short"],
                        "at_edge": r["at_edge"]}
                       for (k, n), r in residuals.items()]).round(2)
print(df_res.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(16, 16))
ax.imshow(to_rgb(gray=em_gray * 0.5, green=superficial_em * 0.6), extent=em_ext)
ARROW_SCALE = 5
for (kind, name), r in residuals.items():
    s = vessel_scans[int(name)] if kind == "scan" else hr_scans[name]
    o = im.apply_affine(A_2p_to_em if kind == "scan" else A_2p_to_em_field[name], s.outline_retina())
    col = "y" if kind == "scan" else "c"
    ax.plot(*o.T, c=col, lw=0.6, alpha=0.7)
    if not (0 < r["centre"][0] < ex and 0 < r["centre"][1] < ey):
        continue  # scan centred outside the EM volume (only clips its edge)
    reliable = r["score"] > 1 and not r["at_edge"]
    one_d = r["peak_long"] > PEAK_LONG_MAX_UM
    ax.annotate("", xy=r["centre"] + ARROW_SCALE * np.array([r["dx"], r["dy"]]), xytext=r["centre"],
                arrowprops=dict(arrowstyle="->", color=col if reliable else "0.5", lw=2, ls="--" if one_d else "-"))
    ax.text(*r["centre"], f" {name}\n {np.hypot(r['dx'], r['dy']):.0f} um, {r['rot_deg']:+.0f} deg"
                          f"{' (1-D)' if one_d else ''}\n score {r['score_0']:.2f}->{r['score']:.2f}",
            color=col if reliable else "0.6", fontsize=9, va="top")
ax.set_xlim(0, ex)
ax.set_ylim(ey, 0)
ax.set_xlabel("EM x (um)")
ax.set_ylabel("EM y (um)")
ax.set_title(f"2p correction per vessel scan (yellow) and HR field (cyan), arrows x{ARROW_SCALE}; "
             "gray = weak (score <= 1 SD or at the search edge); dashed / (1-D) = only constrained across one vessel")
savefig("04_residuals_map.png", dpi=110)

# %%
keys = list(residuals)
fig, axs = plt.subplots(len(keys), 3, figsize=(18, 6 * len(keys)))
for row, key in enumerate(keys):
    r = residuals[key]
    mask = mask_fit[r["crop"]]
    ext = [r["F_crop"][0, 2] - RES_FIT / 2, r["F_crop"][0, 2] + (mask.shape[1] - 0.5) * RES_FIT,
           r["F_crop"][1, 2] + (mask.shape[0] - 0.5) * RES_FIT, r["F_crop"][1, 2] - RES_FIT / 2]
    for col, (A, t) in enumerate([(r["A"], f"as registered (score {r['score_0']:.2f})"),
                                  (corrected_affine(r, r["A"]),
                                   f"corrected: ({r['dx']:+.0f}, {r['dy']:+.0f}) um, {r['rot_deg']:+.0f} deg "
                                   f"(score {r['score']:.2f})")]):
        w = im.warp_into_frame(r["img"], A, r["F_crop"], mask.shape)
        axs[row, col].imshow(to_rgb(magenta=scale01(w), green=mask * 0.8), extent=ext)
        axs[row, col].set_title(f"{key[0]} {key[1]}: {t}", fontsize=10)
    lim = (r["scores"].shape[0] // 2) * RES_FIT
    # scores are indexed by EM-mask shift = -(2p correction): flip to show the correction, y down
    h = axs[row, 2].imshow(r["scores"][::-1, ::-1], extent=[-lim, lim, lim, -lim], cmap="magma")
    axs[row, 2].plot(0, 0, "w+", ms=12)
    axs[row, 2].plot(r["dx"], r["dy"], "co", mfc="none", ms=12)
    axs[row, 2].set_xlabel("2p correction x (um)")
    axs[row, 2].set_ylabel("2p correction y (um)")
    axs[row, 2].set_title(f"score vs translation at {r['rot_deg']:+.0f} deg")
    plt.colorbar(h, ax=axs[row, 2], shrink=0.7)
savefig("05_residuals_detail.png", dpi=60)

# %% [markdown]
# ## The main vessel
#
# One large vessel crosses the whole volume (x ~ 600-650 um in EM). Its
# lumen is the brightest elongated structure in the EM slice, so its
# centreline can be traced from the EM image alone, and compared with the
# 2p SR101 vessel over ~1 mm. The 2p vessel is traced per vessel scan, so
# stitching jumps (offset changes between scans) separate from drifts
# within one rigid scan (rotation). The vessel runs along EM y, so this
# measures the across-vessel (x) offset only.

# %%
MAIN_VESSEL_X_UM = (520, 720)  # EM x range containing the vessel (from 03_overlay_em_frame)
MAIN_VESSEL_Y_UM = (60, 1000)  # EM y range where the EM lumen is traceable
TRACE_STEP_UM = 5
PEAK_MIN_Z = 2.5  # 2p peak must stand out this much (SD) within +-SEARCH_UM of the EM centreline
SEARCH_UM = 40


def local_normalize(img, valid, sigma_um):
    """(img - local mean) / local SD within `valid`, Gaussian windows of `sigma_um`."""
    s = sigma_um / res_em
    x = np.where(valid, img, 0.0)
    w = ndimage.gaussian_filter(valid.astype(float), s) + 1e-6
    m = ndimage.gaussian_filter(x, s) / w
    v = ndimage.gaussian_filter(np.where(valid, (img - m) ** 2, 0.0), s) / w
    return np.where(valid, (img - m) / np.sqrt(v + 1e-6), 0.0)


def trace_ridge(score, x_range, y_range, band_um=10, width_um=8, max_jump_um=6):
    """Brightest continuous vertical path: per y-band column profiles, joined by Viterbi
    with at most `max_jump_um` x change per step. Returns (y, x, score at x)."""
    c0, c1 = int(x_range[0] / res_em), int(x_range[1] / res_em)
    xs = (np.arange(c0, c1) + 0.5) * res_em
    sm = ndimage.uniform_filter1d(score, max(1, int(width_um / res_em)), axis=1)
    ys = np.arange(*y_range, TRACE_STEP_UM)
    P = np.array([sm[int((y - band_um / 2) / res_em):int((y + band_um / 2) / res_em), c0:c1].mean(0) for y in ys])
    k = int(max_jump_um / res_em)
    acc, back = P[0].copy(), []
    for i in range(1, len(P)):
        arg = np.array([max(0, j - k) + np.argmax(acc[max(0, j - k):j + k + 1]) for j in range(len(acc))])
        back.append(arg)
        acc = acc[arg] + P[i]
    path = [int(np.argmax(acc))]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    path = path[::-1]
    return ys, xs[path], P[np.arange(len(P)), path]


em_norm = local_normalize(np.nan_to_num(em_mosaic), has_em, 25)
ys_em, xs_em, zs_em = trace_ridge(em_norm, MAIN_VESSEL_X_UM, MAIN_VESSEL_Y_UM)
# Drop centreline points next to missing EM tiles (the trace wanders there) or with a weak lumen.
em_cov = np.array([has_em[int((y - 5) / res_em):int((y + 5) / res_em), int((x - 15) / res_em):int((x + 15) / res_em)].mean()
                   for y, x in zip(ys_em, xs_em)])
good = (em_cov > 0.95) & (zs_em > 0.5)
print(f"EM centreline: kept {good.sum()} / {len(ys_em)} points, x from {xs_em[good].min():.0f} to {xs_em[good].max():.0f} um")
ys_em, xs_em = ys_em[good], xs_em[good]


def trace_2p_near(img, ys, xs):
    """x of the SR101 peak within +-SEARCH_UM of the EM centreline, per y (NaN if none / not covered)."""
    out = np.full(len(ys), np.nan)
    for i, (y, x) in enumerate(zip(ys, xs)):
        c0 = int((x - SEARCH_UM) / res_em)
        band = img[int((y - 5) / res_em):int((y + 5) / res_em), c0:int((x + SEARCH_UM) / res_em)]
        if band.size == 0 or not np.isfinite(band).all():
            continue
        prof = ndimage.uniform_filter1d(band.mean(0), int(8 / res_em))
        zp = (prof - np.median(prof)) / (prof.std() + 1e-6)
        j = int(np.argmax(zp))
        if zp[j] >= PEAK_MIN_Z:
            out[i] = (c0 + j + 0.5) * res_em
    return out


def robust_line(y, dx):
    """dx ~= a + b*y, refit once without outliers. Returns (a, b, keep)."""
    b, a = np.polyfit(y, dx, 1)
    r = dx - (a + b * y)
    keep = np.abs(r) < 2.5 * np.median(np.abs(r)) + 1
    b, a = np.polyfit(y[keep], dx[keep], 1)
    return a, b, keep


def main_vessel_offsets(A_reg):
    """Per vessel scan: across-vessel offset x_2p - x_EM along the EM centreline."""
    out = {}
    for s, img in zip(vessel_scans, vessel_imgs):
        o = im.apply_affine(A_reg, s.outline_retina())
        if o[:, 0].max() < MAIN_VESSEL_X_UM[0] or o[:, 0].min() > MAIN_VESSEL_X_UM[1]:
            continue
        x2p = trace_2p_near(im.warp_into_frame(img, im.compose_affines(A_reg, s.affine), A_em, em_shape), ys_em, xs_em)
        ok = np.isfinite(x2p)
        if ok.sum() >= 5:
            out[s.name.rsplit("_", 1)[1]] = (ys_em[ok], x2p[ok] - xs_em[ok])
    return out


offsets = main_vessel_offsets(A_2p_to_em)
main_rows = []
for name, (y, dx) in offsets.items():
    a, b, keep = robust_line(y, dx)
    main_rows.append({"scan": name, "n": int(keep.sum()), "y_from": y.min(), "y_to": y.max(),
                      "median_dx_um": np.median(dx), "slope_deg": np.degrees(np.arctan(b))})
print("main vessel, global registration, per vessel scan:")
print(pd.DataFrame(main_rows).sort_values("y_from").round(1).to_string(index=False))

# %% [markdown]
# Does a per-field refinement (rotation +0.7..+2.1 deg, scale 1.06..1.08 on
# top of the global fit) extrapolate better along the vessel? Same per-scan
# offsets, mapped with global + each field's refinement instead.

# %%
variants = {"global": A_2p_to_em, **{f"global + {f}": A_2p_to_em_field[f] for f in FIELDS}}
summary = []
for vname, A_reg in variants.items():
    for name, (y, dx) in main_vessel_offsets(A_reg).items():
        if len(y) >= 15:
            a, b, keep = robust_line(y, dx)
            summary.append({"registration": vname, "scan": name, "median_dx_um": np.median(dx[keep]),
                            "slope_deg": np.degrees(np.arctan(b))})
print(pd.DataFrame(summary).pivot(index="registration", columns="scan").round(1).to_string())

# %%
scan_colors = {name: f"C{i}" for i, name in enumerate(offsets)}
fig, axs = plt.subplots(1, 3, figsize=(20, 14), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.3]})
axs[0].imshow(em_gray, cmap="gray", extent=em_ext)
axs[1].imshow(np.clip(sr101_em, 0, 1.2), cmap="magma", extent=em_ext)
for ax in axs[:2]:
    ax.plot(xs_em, ys_em, "c-", lw=1, label="EM lumen centreline")
    for name, (y, dx) in offsets.items():
        ax.plot(np.interp(y, ys_em, xs_em) + dx, y, ".", ms=3, c=scan_colors[name], label=f"2p, scan {name}")
    ax.set_xlim(MAIN_VESSEL_X_UM[0] - 20, MAIN_VESSEL_X_UM[1] + 20)
    ax.set_xlabel("EM x (um)")
axs[0].set_ylim(MAIN_VESSEL_Y_UM[1] + 50, MAIN_VESSEL_Y_UM[0] - 50)
axs[0].set_ylabel("EM y (um)")
axs[0].set_title("EM (zp050)")
axs[1].set_title("2p SR101 mosaic (global 2p_to_em)")
axs[0].legend(loc="lower left", fontsize=8)
for name, (y, dx) in offsets.items():
    a, b, keep = robust_line(y, dx)
    axs[2].plot(dx, y, ".", c=scan_colors[name], ms=5, label=f"scan {name}")
    axs[2].plot(a + b * y, y, "-", c=scan_colors[name], lw=1)
axs[2].axvline(0, c="k", lw=0.8)
for f, d in hr_em.items():
    cy = d["outline"][:4, 1].mean()
    axs[2].axhline(cy, c="c", lw=0.5, ls=":")
    axs[2].text(axs[2].get_xlim()[0], cy, f, color="c", fontsize=8, va="bottom")
axs[2].set_xlabel("x_2p - x_EM across the vessel (um)")
axs[2].set_title("offset along the vessel, per 2p scan (lines: robust linear fits)")
axs[2].legend(fontsize=8)
savefig("06_main_vessel.png", dpi=110)

# %% [markdown]
# ## High-res fields
#
# The 5 GCL fields carry the matched cells, so this is where the
# registration is constrained best (per-field RMSE ~4 um). Top: EM slice,
# vessel mask (green), matched nuclei (yellow). Bottom: + HR SR101
# (magenta) under global + per-field registration.

# %%
fig, axs = plt.subplots(2, 5, figsize=(30, 12))
for j, (f, d) in enumerate(hr_em.items()):
    o = d["outline"]
    (x0, y0), (x1, y1) = o.min(0) - 15, o.max(0) + 15
    r = slice(int(y0 / res_em), int(y1 / res_em))
    c = slice(int(x0 / res_em), int(x1 / res_em))
    ext = [c.start * res_em, c.stop * res_em, r.stop * res_em, r.start * res_em]
    for i, rgb in enumerate([to_rgb(gray=em_gray[r, c]), to_rgb(gray=em_gray[r, c], magenta=scale01(d["sr101"][r, c]))]):
        axs[i, j].imshow(rgb, extent=ext)
        axs[i, j].contour(vessel_mask[r, c], levels=[0.5], colors="lime", linewidths=0.8,
                          extent=[ext[0], ext[1], ext[3], ext[2]])
        axs[i, j].plot(*o.T, c="c", lw=1)
        sel = (nuc_um[:, 0] > x0) & (nuc_um[:, 0] < x1) & (nuc_um[:, 1] > y0) & (nuc_um[:, 1] < y1)
        axs[i, j].scatter(*nuc_um[sel, :2].T, s=8, c="y")
        axs[i, j].set_xlim(ext[0], ext[1])
        axs[i, j].set_ylim(ext[2], ext[3])
    axs[0, j].set_title(f"{f}: EM ({EM_Z_BACKGROUND}) + vessel mask + matched nuclei")
    axs[1, j].set_title(f"{f}: + HR SR101 (global + per-field)")
savefig("07_hr_fields.png", dpi=110)
