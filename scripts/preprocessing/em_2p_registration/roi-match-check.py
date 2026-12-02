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
# # 2p ROI <-> EM cell matches: are they right?
#
# Checks every manual 2p ROI -> EM cell match in the EM-2p mapping sheet
# against the full list of EM GCL nuclei (not just the matched ones), field
# by field, in two independent ways:
#
# 1. **Match-based.** A robust affine 2p -> EM map per field is fit on the
#    manual matches (outliers trimmed). Each match is then predicted
#    leave-one-out and compared with *all* EM nuclei nearby: distance to its
#    assigned nucleus vs. the nearest other one, a match probability, and an
#    optimal one-to-one assignment (Hungarian) of all ROIs to all nuclei that
#    may pick a different nucleus.
# 2. **Match-free.** The field's ROI constellation is located in the EM
#    nucleus map by brute-force correlation over flip x rotation x scale x
#    translation in a 300 um window (the stored registration only centres
#    the window), refined by ICP. Its one-to-one assignment is compared with
#    the manual one. If the soma pattern alone picks the same transform and
#    the same cells, the matches do not depend on how they were made.
#
# 2p ROI positions are `df_rois` (retinal frame), EM nuclei are the GCL
# nuclei of the master sheets (`known_ids.csv` of eyewire2-nuc-finder).
# Nuclei found by nuc-finder but not (yet) in the sheets are only used as a
# flag: an ROI near such a candidate may belong to a cell missing from the
# list.
#
# Writes `roi_match_check.csv` (per ROI) and `roi_match_fields.yaml` (per-field
# 2p -> EM affine and focal plane) next to this script and figures to
# `./figures/roi_match_check/`.

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from eyewire2_functional_analysis import data_loader, image_mosaics as im, registration
from eyewire2_functional_analysis.paths import PROJECT_ROOT

# %%
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures", "roi_match_check")
os.makedirs(FIG_DIR, exist_ok=True)
OUT_FILE = os.path.join(HERE, "roi_match_check.csv")
FIELDS_FILE = os.path.join(HERE, "roi_match_fields.yaml")

WORKSPACE = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))
with open(os.path.join(WORKSPACE, "config.yaml")) as f:
    NUC_FINDER_OUTPUT = yaml.safe_load(f)["data"]["nuc_finder_output"]
NUCLEI_FILE = os.path.join(NUC_FINDER_OUTPUT, "known", "known_ids.csv")
NF_CANDIDATES_FILE = os.path.join(NUC_FINDER_OUTPUT, "GCL", "missing_GCL_nuclei 2026-04-15.csv")
REG_FILE = os.path.join(data_loader.DATA_REGISTRATION, data_loader.EM_2P_REGISTRATION_FILE)

VOXEL_UM = np.array(im.EM_VOXEL_NM) / 1000

OUTLIER_SIGMA = 3.5  # trim matches farther than this many sigma (2-D, Rayleigh) from the robust fit
SIGMA_MIN_UM = 1.0  # floor of the per-field position noise (xy, per axis)
SIGMA_Z_MIN_UM = 1.0  # floor of the per-field depth noise
CANDIDATE_RADIUS_UM = 15  # EM nuclei considered around a predicted ROI position
MAX_MATCH_UM = 8  # one-to-one assignment: pairs farther apart in xy are not allowed
CHI2_UNASSIGNED = 36  # one-to-one assignment: cost of leaving an ROI unassigned (= a 6 sigma mismatch)
P_CONFIDENT = 0.9  # match probability above which a consistent match counts as confirmed
OFFSET_SIGMA = 3  # consistent, confident matches farther than this (xy or z, in sigma) are "offset"
NF_FLAG_UM = 4  # flag ROIs whose predicted position is this close to an unlisted nuc-finder candidate

# match-free search
SEARCH_HALF_UM = 150
SEARCH_RES_UM = 1.0
BLOB_SIGMA_UM = 2.0
SEARCH_ANGLES_DEG = np.arange(-180, 180, 2.0)  # rotation on top of the shape learned from the other fields
SEARCH_SCALES = np.arange(0.94, 1.07, 0.03)  # relative to that shape
SEARCH_FLIPS = (False, True)  # True: mirrored 2p (the wrong handedness, as a control)
ICP_MAX_UM = 4

CLASS_COLORS = {"confirmed": "tab:green", "offset": "gold", "ambiguous": "tab:orange", "conflict": "tab:red",
                "no EM cell (sheet)": "tab:purple", "unmatched": "tab:gray"}


def savefig(name, dpi=150):
    path = os.path.join(FIG_DIR, name)
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"wrote {path}")


def fit_affine(P, E):
    """2x3 affine A with E ~= A @ [P, 1] (least squares)."""
    A, *_ = np.linalg.lstsq(np.c_[P, np.ones(len(P))], E, rcond=None)
    return A.T


def rayleigh_sigma(d):
    """Per-axis sigma of isotropic 2-D Gaussian errors from their distances."""
    return max(float(np.sqrt(np.mean(d ** 2) / 2)), SIGMA_MIN_UM)


def robust_affine(P, E, n_iter=10):
    """Affine fit with iterative trimming of matches beyond OUTLIER_SIGMA. Returns (A, inlier mask, sigma)."""
    inl = np.ones(len(P), bool)
    for _ in range(n_iter):
        A = fit_affine(P[inl], E[inl])
        d = np.linalg.norm(im.apply_affine(A, P) - E, axis=1)
        sigma = rayleigh_sigma(d[inl])
        new = d < OUTLIER_SIGMA * sigma
        if (new == inl).all():
            break
        inl = new
    return A, inl, sigma


def robust_plane(xy, z, n_iter=10):
    """z ~= a*x + b*y + c with iterative 3-sigma trimming. Returns (coef, sigma_z)."""
    inl = np.ones(len(z), bool)
    for _ in range(n_iter):
        coef, *_ = np.linalg.lstsq(np.c_[xy[inl], np.ones(inl.sum())], z[inl], rcond=None)
        r = z - np.c_[xy, np.ones(len(z))] @ coef
        sz = max(float(np.sqrt(np.mean(r[inl] ** 2))), SIGMA_Z_MIN_UM)
        new = np.abs(r) < 3 * sz
        if (new == inl).all():
            break
        inl = new
    return coef, sz


def chi2(pred_xy, pred_z, j, sigma, sigma_z):
    """Squared normalised distance of predicted ROI position(s) to nucleus/nuclei `j` (xy + depth)."""
    d = np.linalg.norm(nuc_xyz[j, :2] - pred_xy, axis=-1)
    return (d / sigma) ** 2 + ((nuc_xyz[j, 2] - pred_z) / sigma_z) ** 2


def one_to_one(pred_xy, pred_z, sigma, sigma_z, compete):
    """Optimal one-to-one assignment (min. summed chi2) of the ROIs in `compete` to EM nuclei; pairs
    farther than MAX_MATCH_UM in xy are not allowed, leaving an ROI unassigned costs CHI2_UNASSIGNED.
    Returns the nucleus index per ROI (-1: none / not competing)."""
    idx = np.flatnonzero(compete)
    cand = np.array(sorted(set().union(*[nuc_tree.query_ball_point(p, CANDIDATE_RADIUS_UM) for p in pred_xy[idx]])))
    D = np.linalg.norm(pred_xy[idx, None, :] - nuc_xyz[cand][None, :, :2], axis=2)
    X = chi2(pred_xy[idx, None, :], pred_z[idx, None], cand[None, :], sigma, sigma_z)
    C = np.full((len(idx), len(cand) + len(idx)), 1e9)
    C[:, :len(cand)] = np.where(D <= MAX_MATCH_UM, X, 1e9)
    C[np.arange(len(idx)), len(cand) + np.arange(len(idx))] = CHI2_UNASSIGNED
    r_i, c_i = linear_sum_assignment(C)
    out = np.full(len(pred_xy), -1)
    out[idx[r_i]] = [cand[c] if c < len(cand) else -1 for c in c_i]
    return out


def vox_str(xyz_um):
    v = np.round(np.asarray(xyz_um) / VOXEL_UM).astype(int)
    return f"{v[0]}, {v[1]}, {v[2]}"


# %% [markdown]
# ## Data

# %%
df_rois, df_fields, _ = data_loader.load_all_dfs(data_loader.DATA_2P)
df_map = pd.read_csv(os.path.join(data_loader.DATA_SS, data_loader.MAP_SHEET))
df_map[["em_x_um", "em_y_um", "em_z_um"]] = (
    df_map["Nuc Coords"].str.split(",", expand=True).apply(pd.to_numeric, errors="coerce").to_numpy() * VOXEL_UM)
reg = registration.load_registration(REG_FILE)

known = pd.read_csv(NUCLEI_FILE, low_memory=False)
nuc = known[(known["kind"] == "nuc") & known["current"].astype(bool) & (known["layer"] == "GCL")
            & known["Nuc_x"].notna()].drop_duplicates("id").reset_index(drop=True)
nuc_xyz = nuc[["Nuc_x", "Nuc_y", "Nuc_z"]].to_numpy() * VOXEL_UM
print(f"{len(nuc)} EM GCL nuclei (sheets: {nuc['sheet'].value_counts().to_dict()})")

# Assigned nuclei that are not in the list (e.g. edited since) are added, so every match can be scored.
tree3 = cKDTree(nuc_xyz)
assigned = df_map[["em_x_um", "em_y_um", "em_z_um"]].dropna().to_numpy()
d, _ = tree3.query(assigned)
extra = assigned[d > 0.5]
if len(extra):
    print(f"{len(extra)} assigned nuclei are not in the GCL nucleus list; added for scoring: "
          f"{[vox_str(x) for x in extra]}")
    nuc_xyz = np.vstack([nuc_xyz, extra])
    nuc = pd.concat([nuc, pd.DataFrame({"sheet": "mapping sheet only", "Index": None}, index=range(len(extra)))],
                    ignore_index=True)
nuc_tree = cKDTree(nuc_xyz[:, :2])
nuc_index = {tuple(np.round(x, 3)): i for i, x in enumerate(nuc_xyz)}
df_map["nuc_i"] = [nuc_index.get(tuple(np.round(x, 3))) if np.isfinite(x).all() else None
                   for x in df_map[["em_x_um", "em_y_um", "em_z_um"]].to_numpy()]
df_map["nuc_i"] = pd.array(df_map["nuc_i"], dtype="Int64")

nf = pd.read_csv(NF_CANDIDATES_FILE)
nf_xyz = nf[["x_voxel", "y_voxel", "z_voxel"]].to_numpy() * VOXEL_UM
nf_xyz = nf_xyz[(nf["max_extent_um"] < 30).to_numpy() & (tree3.query(nf_xyz)[0] > 3)]
nf_tree = cKDTree(nf_xyz[:, :2])
print(f"{len(nf_xyz)} nuc-finder candidate nuclei not in the sheets (flag only)")

# A nucleus matched by ROIs of two different (overlapping) fields is the same cell imaged twice; a
# nucleus matched by two ROIs of the same field is a duplicate.
assigned_rows = df_map.dropna(subset=["nuc_i"])
fields_of_nuc = assigned_rows.groupby("nuc_i")["2p-Field"].apply(list).to_dict()
n_cross = sum(len(set(v)) > 1 for v in fields_of_nuc.values())
n_within = sum(len(v) > len(set(v)) for v in fields_of_nuc.values())
print(f"nuclei matched in two fields (same cell imaged twice): {n_cross}; matched twice within one field: {n_within}")

# %% [markdown]
# ## 1. Match-based check

# %%
rows = []
fits = {}
for field in sorted(df_rois["field"].unique()):
    rois = df_rois[df_rois["field"] == field].reset_index(drop=True)
    P_all = rois[["temporal_nasal_pos_um", "ventral_dorsal_pos_um"]].to_numpy()
    m = rois[["roi_id"]].merge(df_map[df_map["2p-Field"] == field], left_on="roi_id", right_on="2p-ROI", how="left")
    status = np.where(m["2p-ROI"].isna(), "unmatched", np.where(m["nuc_i"].isna(), "no EM cell (sheet)", "matched"))
    matched = status == "matched"
    ai = m["nuc_i"].to_numpy()
    P, E = P_all[matched], nuc_xyz[ai[matched].astype(int), :2]

    A, inl, _ = robust_affine(P, E)
    pred = im.apply_affine(A, P_all)
    idx_m = np.flatnonzero(matched)
    loo = np.zeros(len(P_all), bool)
    for k, i in enumerate(idx_m):  # leave-one-out prediction for every match
        keep = inl.copy()
        keep[k] = False
        pred[i] = im.apply_affine(fit_affine(P[keep], E[keep]), P_all[i:i + 1])[0]
        loo[i] = True
    sigma = rayleigh_sigma(np.linalg.norm(pred[idx_m[inl]] - E[inl], axis=1))
    # depth: the 2p plane cuts the field at an EM z that varies smoothly (tilt); matched nuclei sit on it
    plane, sigma_z = robust_plane(E[inl], nuc_xyz[ai[matched].astype(int)[inl], 2])
    pred_z = np.c_[pred, np.ones(len(pred))] @ plane
    fits[field] = {"A": A, "sigma": sigma, "plane": plane, "sigma_z": sigma_z, "n_inliers": int(inl.sum()),
                   "n_matched": int(matched.sum()), "P": P[inl], "E": E[inl]}

    # optimal one-to-one assignment of the ROIs to the nuclei around them (ROIs the sheet marks as
    # not a single EM cell, e.g. two overlapping cells, do not compete for nuclei)
    hung = one_to_one(pred, pred_z, sigma, sigma_z, compete=status != "no EM cell (sheet)")

    for i in range(len(pred)):
        near = np.array(nuc_tree.query_ball_point(pred[i], CANDIDATE_RADIUS_UM), int)
        x2 = chi2(pred[i], pred_z[i], near, sigma, sigma_z)
        w = np.exp(-x2 / 2)
        a = int(ai[i]) if matched[i] else -1
        alt = near[near != a]
        j_alt = int(alt[np.argmin(chi2(pred[i], pred_z[i], alt, sigma, sigma_z))]) if len(alt) else -1
        if matched[i]:
            d_a = float(np.linalg.norm(nuc_xyz[a, :2] - pred[i]))
            dz_a = float(nuc_xyz[a, 2] - pred_z[i])
            p_a = float(np.exp(-chi2(pred[i], pred_z[i], a, sigma, sigma_z) / 2) / max(w.sum(), 1e-300)) if a in near else 0.0
            if hung[i] != a:
                cls = "conflict"
            elif p_a < P_CONFIDENT:
                cls = "ambiguous"
            elif d_a > OFFSET_SIGMA * sigma or abs(dz_a) > OFFSET_SIGMA * sigma_z:
                cls = "offset"
            else:
                cls = "confirmed"
        else:
            d_a, dz_a, p_a, cls = np.nan, np.nan, np.nan, status[i]
        nuc_fields = fields_of_nuc.get(a, []) if a >= 0 else []
        rows.append({
            "field": field, "roi_id": int(rois.loc[i, "roi_id"]), "sheet_index": m.loc[i, "Index"],
            "sheet_status": status[i], "class": cls,
            "fit_inlier": bool(inl[np.searchsorted(idx_m, i)]) if matched[i] else None,
            "p_assigned": p_a, "d_assigned_um": d_a, "dz_assigned_um": dz_a,
            "d_alt_um": float(np.linalg.norm(nuc_xyz[j_alt, :2] - pred[i])) if j_alt >= 0 else np.inf,
            "dz_alt_um": float(nuc_xyz[j_alt, 2] - pred_z[i]) if j_alt >= 0 else np.nan,
            "pred_em": vox_str([*pred[i], pred_z[i]]),
            "assigned_nuc": vox_str(nuc_xyz[a]) if a >= 0 else "",
            "alt_nuc": vox_str(nuc_xyz[j_alt]) if j_alt >= 0 else "",
            "hungarian_nuc": vox_str(nuc_xyz[hung[i]]) if hung[i] >= 0 else "",
            "hungarian_agrees": bool(hung[i] == a) if matched[i] else None,
            "duplicate_in_field": nuc_fields.count(field) > 1,
            "also_matched_in": ", ".join(sorted(set(nuc_fields) - {field})),
            "nf_candidate_um": nf_tree.query(pred[i])[0] if len(nf_xyz) else np.inf,
            "_pred": pred[i], "_a": a, "_hung": hung[i],
        })
    print(f"{field}: {matched.sum()} matched, {inl.sum()} fit inliers, sigma {sigma:.2f} um/axis (xy), "
          f"focal-plane depth sigma {sigma_z:.2f} um")

df = pd.DataFrame(rows)
print(df.groupby(["field", "class"]).size().unstack(fill_value=0))

# %% [markdown]
# ### Shape of the 2p -> EM map
#
# The per-field affine maps are not similarities (rotation + uniform scale):
# the tn and vd axes are scaled differently and no longer meet at 90 deg in
# EM. If all fields agree, that is a systematic property of the 2p <-> EM
# geometry, and a single global *affine* should beat the stored global
# similarity registration by far.

# %%
def affine_shape(L):
    """Singular values, lengths of the mapped tn / vd unit vectors and the angle between them."""
    c1, c2 = L[:, 0], L[:, 1]
    return {"sv_max": np.linalg.svd(L)[1][0], "sv_min": np.linalg.svd(L)[1][1],
            "tn_scale": np.linalg.norm(c1), "vd_scale": np.linalg.norm(c2),
            "axes_angle_deg": np.degrees(np.arccos(c1 @ c2 / np.linalg.norm(c1) / np.linalg.norm(c2))),
            "mirror": np.linalg.det(L) < 0}


shapes = pd.DataFrame({f: affine_shape(fit["A"][:, :2]) for f, fit in fits.items()}).T
P_m = np.vstack([fit["P"] for fit in fits.values()])
E_m = np.vstack([fit["E"] for fit in fits.values()])
A_global_affine, _, _ = robust_affine(P_m, E_m)
shapes.loc["global affine"] = affine_shape(A_global_affine[:, :2])
print(shapes.round(3).to_string())

res_aff = np.linalg.norm(im.apply_affine(A_global_affine, P_m) - E_m, axis=1)
res_sim = np.linalg.norm(im.apply_affine(im.registration_affine(reg, "2p_to_em"), P_m) - E_m, axis=1)
print(f"all fit-inlier matches (n={len(P_m)}): global affine median {np.median(res_aff):.2f} um "
      f"(RMSE {np.sqrt(np.mean(res_aff ** 2)):.2f}) vs stored global similarity median {np.median(res_sim):.2f} um "
      f"(RMSE {np.sqrt(np.mean(res_sim ** 2)):.2f})")

# %% [markdown]
# ## 2. Match-free check (leave one field out)
#
# Since the map is affine, the search for a field uses the affine *shape*
# (linear part) fit on the matches of the other four fields only, and
# searches the held-out field over a full turn of rotation, a +-6% scale,
# mirroring and all translations in a 300 um window; nothing of the field's
# own matches is used. Both point sets are rendered as Gaussian blobs and
# the correlation over translations (FFT) measures how many ROIs land on
# nuclei (1 = all). The window centre comes from the same leave-one-out
# affine; the window is far larger than its error.

# %%
def blob_image(pts, origin, shape):
    img = np.zeros(shape)
    rc = np.round((pts[:, ::-1] - origin[::-1]) / SEARCH_RES_UM).astype(int)
    ok = (rc >= 0).all(1) & (rc[:, 0] < shape[0]) & (rc[:, 1] < shape[1])
    np.add.at(img, (rc[ok, 0], rc[ok, 1]), 1.0)
    return ndimage.gaussian_filter(img, BLOB_SIGMA_UM / SEARCH_RES_UM)


def candidate_linear(L_shape, angle_deg, scale, flip):
    """Rotate/scale a learned linear 2p -> EM part in EM space; `flip` mirrors the 2p tn axis first."""
    a = np.deg2rad(angle_deg)
    R = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return R @ L_shape @ (np.diag([-1.0, 1.0]) if flip else np.eye(2))


free = {}
for field in sorted(df_rois["field"].unique()):
    sub = df[df["field"] == field]
    rois = df_rois[df_rois["field"] == field]
    P = rois[["temporal_nasal_pos_um", "ventral_dorsal_pos_um"]].to_numpy()
    pc = P - P.mean(0)
    A_lofo, _, _ = robust_affine(np.vstack([fits[f]["P"] for f in fits if f != field]),
                                 np.vstack([fits[f]["E"] for f in fits if f != field]))
    L_shape = A_lofo[:, :2]
    centre = im.apply_affine(A_lofo, P.mean(0)[None])[0]
    origin = centre - SEARCH_HALF_UM
    n = int(2 * SEARCH_HALF_UM / SEARCH_RES_UM) + 1
    em_img = blob_image(nuc_xyz[:, :2], origin, (n, n))
    half_k = int(np.abs(pc).max() * SEARCH_SCALES.max() / SEARCH_RES_UM) + 4 * int(BLOB_SIGMA_UM) + 1
    k_origin = -np.array([half_k, half_k]) * SEARCH_RES_UM
    self_peak = None
    best = {"score": -np.inf}
    by_angle = {flip: np.full(len(SEARCH_ANGLES_DEG), -np.inf) for flip in SEARCH_FLIPS}
    for flip in SEARCH_FLIPS:
        for ia, ang in enumerate(SEARCH_ANGLES_DEG):
            for s in SEARCH_SCALES:
                M = candidate_linear(L_shape, ang, s, flip)
                k_img = blob_image(pc @ M.T, k_origin, (2 * half_k + 1, 2 * half_k + 1))
                if self_peak is None:
                    self_peak = (k_img ** 2).sum()
                corr = fftconvolve(em_img, k_img[::-1, ::-1], mode="same") / self_peak
                j = np.argmax(corr)
                if corr.flat[j] > by_angle[flip][ia]:
                    by_angle[flip][ia] = corr.flat[j]
                if corr.flat[j] > best["score"]:
                    r, c = np.unravel_index(j, corr.shape)
                    best = {"score": corr.flat[j], "flip": flip, "angle": ang, "scale": s, "M": M, "corr": corr,
                            "t": origin + np.array([c, r]) * SEARCH_RES_UM}
    # uniqueness: best translation elsewhere at the best transform, and best other rotation
    rr, cc = np.mgrid[:n, :n]
    r0, c0 = np.round((best["t"][::-1] - origin[::-1]) / SEARCH_RES_UM).astype(int)
    far = np.hypot(rr - r0, cc - c0) * SEARCH_RES_UM > 6
    second_t = best["corr"][far].max()
    ang_d = np.abs((SEARCH_ANGLES_DEG - best["angle"] + 180) % 360 - 180)
    second_a = max(by_angle[best["flip"]][ang_d > 8].max(), by_angle[not best["flip"]].max())

    # ICP refinement from the best similarity, then one-to-one assignment
    A = np.column_stack([best["M"], best["t"] - best["M"] @ P.mean(0)])
    for _ in range(30):
        dd, jj = nuc_tree.query(im.apply_affine(A, P))
        keep = dd < ICP_MAX_UM
        A_new = fit_affine(P[keep], nuc_xyz[jj[keep], :2])
        if np.allclose(A_new, A, atol=1e-6):
            break
        A = A_new
    pred = im.apply_affine(A, P)
    # noise and focal plane from the pattern-based (ICP) pairs, not from the field's manual matches
    dd, jj = nuc_tree.query(pred)
    keep = dd < ICP_MAX_UM
    sigma_free = rayleigh_sigma(dd[keep])
    plane_free, sigma_z_free = robust_plane(nuc_xyz[jj[keep], :2], nuc_xyz[jj[keep], 2])
    roi_order = sub.set_index("roi_id").loc[rois["roi_id"].to_numpy()]
    hung = one_to_one(pred, np.c_[pred, np.ones(len(pred))] @ plane_free, sigma_free, sigma_z_free,
                      compete=(roi_order["sheet_status"] != "no EM cell (sheet)").to_numpy())
    a = roi_order["_a"].to_numpy()
    matched = a >= 0
    agree = hung[matched] == a[matched]
    shift = np.linalg.norm(pred - im.apply_affine(fits[field]["A"], P), axis=1)
    free[field] = dict(best, second_t=second_t, second_a=second_a, by_angle=by_angle, origin=origin, A=A,
                       hung=hung, roi_ids=rois["roi_id"].to_numpy())
    df.loc[sub.index, "matchfree_nuc"] = [vox_str(nuc_xyz[h]) if h >= 0 else "" for h in hung]
    df.loc[sub.index, "matchfree_agrees"] = np.where(matched, hung == a, None)
    print(f"{field}: best mirrored={best['flip']}, rotation={best['angle']:+.0f} deg, scale={best['scale']:.2f} "
          f"(relative to the other fields' shape), "
          f"score {best['score']:.2f} (2nd: other position {second_t:.2f}, other rotation/flip {second_a:.2f}) | "
          f"match-free vs match-based fit: median {np.median(shift):.2f} um, max {shift.max():.2f} um | "
          f"same nucleus for {agree.sum()} / {matched.sum()} matched ROIs")

# %% [markdown]
# ## Summary and output

# %%
df["match_free_disagrees"] = df["matchfree_agrees"].eq(False)
summary = df.groupby("field").agg(
    rois=("roi_id", "size"), matched=("sheet_status", lambda s: (s == "matched").sum()),
    **{k: ("class", lambda s, k=k: (s == k).sum()) for k in ["confirmed", "offset", "ambiguous", "conflict"]},
    match_free_disagrees=("match_free_disagrees", "sum"), duplicate_in_field=("duplicate_in_field", "sum"),
    shared_with_other_field=("also_matched_in", lambda s: (s != "").sum()),
    sigma_xy_um=("field", lambda s: fits[s.iloc[0]]["sigma"]), sigma_z_um=("field", lambda s: fits[s.iloc[0]]["sigma_z"]))
print(summary.round(2).to_string())

flagged = df[df["class"].isin(["ambiguous", "conflict", "no EM cell (sheet)", "unmatched"])
             | df["match_free_disagrees"] | df["duplicate_in_field"] | (df["nf_candidate_um"] < NF_FLAG_UM)]
cols = ["field", "roi_id", "sheet_index", "class", "p_assigned", "d_assigned_um", "dz_assigned_um", "d_alt_um",
        "dz_alt_um", "matchfree_agrees", "duplicate_in_field", "assigned_nuc", "alt_nuc", "hungarian_nuc"]
print(f"\n{len(flagged)} flagged ROIs:")
print(flagged[cols].round(2).to_string(index=False))

df.drop(columns=[c for c in df.columns if c.startswith("_")] + ["match_free_disagrees"]).round(3).to_csv(OUT_FILE, index=False)
print(f"wrote {OUT_FILE}")

# per-field maps, for the image overlays (field-overlays.py)
field_fits = {f: {
    "affine_2p_to_em": np.round(fit["A"], 6).tolist(),
    "affine_2p_to_em_match_free": np.round(free[f]["A"], 6).tolist(),
    "focal_plane_z_um": np.round(fit["plane"], 6).tolist(),
    "sigma_xy_um": round(fit["sigma"], 3), "sigma_z_um": round(fit["sigma_z"], 3),
    "n_matched": fit["n_matched"], "n_fit_inliers": fit["n_inliers"],
} for f, fit in fits.items()}
with open(FIELDS_FILE, "w") as fh:
    fh.write("# Per-field 2p -> EM maps fit by roi-match-check.py. 2p: (temporal_nasal_pos_um, ventral_dorsal_pos_um)\n"
             "# of df_rois; EM: (x, y) um. affine_2p_to_em: robust affine on the field's manual matches;\n"
             "# _match_free: found without them (blob search + ICP). focal_plane_z_um: (a, b, c) with EM z = a*x + b*y + c.\n")
    yaml.safe_dump(field_fits, fh, sort_keys=False, default_flow_style=None)
print(f"wrote {FIELDS_FILE}")

# %% [markdown]
# ## Figures
#
# Per field, in the EM frame: all EM GCL nuclei (circles, ~soma size; black
# edge = assigned to an ROI; orange x = nuc-finder candidate not in the
# sheets), each ROI at its leave-one-out predicted position coloured by
# class, with a line to its assigned nucleus (red dashed: to the nucleus the
# one-to-one assignment prefers instead).

# %%
fig, axs = plt.subplots(1, 5, figsize=(40, 9))
for ax, (field, sub) in zip(axs, df.groupby("field")):
    pred = np.vstack(sub["_pred"])
    lo, hi = pred.min(0) - 12, pred.max(0) + 12
    sel = np.flatnonzero(((nuc_xyz[:, :2] > lo) & (nuc_xyz[:, :2] < hi)).all(1))
    used = set(sub["_a"])
    for j in sel:
        ax.add_patch(plt.Circle(nuc_xyz[j, :2], 3.0, fc="0.85", ec="k" if j in used else "0.6",
                                lw=1.2 if j in used else 0.5))
    nsel = ((nf_xyz[:, :2] > lo) & (nf_xyz[:, :2] < hi)).all(1)
    ax.plot(*nf_xyz[nsel, :2].T, "x", c="tab:orange", ms=7, mew=2)
    for _, r in sub.iterrows():
        p = r["_pred"]
        if r["_a"] >= 0:
            ax.plot(*np.c_[p, nuc_xyz[r["_a"], :2]], c="k", lw=0.8)
        if r["class"] == "conflict" and r["_hung"] >= 0:
            ax.plot(*np.c_[p, nuc_xyz[r["_hung"], :2]], "--", c="tab:red", lw=1.2)
        ax.plot(*p, "o", c=CLASS_COLORS[r["class"]], ms=5)
        if r["class"] != "confirmed":
            ax.annotate(str(r["roi_id"]), p, xytext=(3, 3), textcoords="offset points", fontsize=8,
                        color=CLASS_COLORS[r["class"]])
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(hi[1], lo[1])
    ax.set_aspect("equal")
    counts = sub["class"].value_counts()
    ax.set_title(f"{field} (sigma {fits[field]['sigma']:.1f} um): "
                 + ", ".join(f"{counts.get(k, 0)} {k}" for k in CLASS_COLORS if counts.get(k, 0)), fontsize=10)
    ax.set_xlabel("EM x (um)")
axs[0].set_ylabel("EM y (um)")
for k, c in CLASS_COLORS.items():
    axs[-1].plot([], [], "o", c=c, label=k)
axs[-1].plot([], [], "x", c="tab:orange", mew=2, label="nuc-finder candidate (not in sheets)")
axs[-1].legend(loc="lower right", fontsize=8)
savefig("01_matches_per_field.png")

# %%
fig, axs = plt.subplots(2, 5, figsize=(32, 12))
for j, (field, fr) in enumerate(free.items()):
    for flip, ls in zip(SEARCH_FLIPS, ["-", ":"]):
        axs[0, j].plot(SEARCH_ANGLES_DEG, fr["by_angle"][flip], ls, label="mirrored 2p (control)" if flip else "as imaged")
    axs[0, j].axvline(fr["angle"], c="r", lw=0.5)
    axs[0, j].set_xlabel("rotation on top of the other fields' shape (deg)")
    axs[0, j].set_ylabel("best score over scale and translation")
    axs[0, j].set_title(f"{field}: best {fr['angle']:+.0f} deg, scale {fr['scale']:.2f}, mirrored={fr['flip']}")
    axs[0, j].legend(fontsize=8)
    n = fr["corr"].shape[0]
    ext = [fr["origin"][0], fr["origin"][0] + n * SEARCH_RES_UM, fr["origin"][1] + n * SEARCH_RES_UM, fr["origin"][1]]
    h = axs[1, j].imshow(fr["corr"], extent=ext, cmap="magma")
    axs[1, j].plot(*fr["t"], "co", mfc="none", ms=14)
    axs[1, j].set_title(f"score over translation (peak {fr['score']:.2f}, next {fr['second_t']:.2f} "
                        f"elsewhere, {fr['second_a']:.2f} at other rotations)", fontsize=9)
    axs[1, j].set_xlabel("EM x (um)")
    plt.colorbar(h, ax=axs[1, j], shrink=0.7)
savefig("02_match_free_search.png", dpi=110)

# %%
m = df[df["sheet_status"] == "matched"]
fig, axs = plt.subplots(1, 2, figsize=(13, 6))
for cls, g in m.groupby("class"):
    axs[0].scatter(g["d_assigned_um"], np.minimum(g["d_alt_um"], 20), s=12, c=CLASS_COLORS[cls], label=f"{cls} ({len(g)})")
axs[0].plot([0, 20], [0, 20], "k--", lw=0.8)
axs[0].set_xlabel("distance to assigned nucleus (um, leave-one-out)")
axs[0].set_ylabel("distance to nearest other nucleus (um)")
axs[0].legend()
axs[1].hist(m["d_assigned_um"], bins=np.arange(0, 12.5, 0.5), color="0.4", label="to assigned nucleus")
axs[1].hist(np.minimum(m["d_alt_um"], 12), bins=np.arange(0, 12.5, 0.5), histtype="step", color="tab:red", lw=2,
            label="to nearest other nucleus")
axs[1].set_xlabel("distance from predicted ROI position (um)")
axs[1].set_ylabel("matched ROIs")
axs[1].legend()
savefig("03_match_distances.png")
