"""Wide-field 2p and EM image mosaics in a shared coordinate frame.

Builds the *images* needed to compare 2p and EM directly (rather than only
matched soma coordinates), e.g. to check the 2p <-> EM registration with
blood vessels:

- 2p: raw ScanM recordings (``.smp``/``.smh``) placed by their stage position
  relative to the optic disc, in the retinal frame of ``df_rois``
  (``temporal_nasal_pos_um``, ``ventral_dorsal_pos_um``). The pixel -> retina
  convention is the one djimaging uses for ROI positions
  (``RelativeRoiLocationWrtField`` + ``get_retinal_position``), so a scan
  pixel and a ``df_rois`` ROI at the same place get the same coordinate.
  A raw frame from ``SMP.getData(crop=True)`` is the transpose of the field
  images in ``df_fields`` (``ch0_average``, ``roi_mask``).
- EM: the nuc-finder tile slices
  (``<nuc_finder_output>/GCL/tiles/rRRRRR_cCCCCC/<z_name>_em.png`` and
  ``_seg.npz``, 4096^2 px at 16 nm, stored in CloudVolume ``(x, y)`` order),
  downsampled into one mosaic in EM micrometres (``em_x_um``, ``em_y_um``).

Every placement is a 2x3 affine matrix mapping the ``(row, col)`` pixel index
of an image to the 2-D coordinates ``(u, v)`` of a frame (2p: ``(tn, vd)``,
the order the 2p <-> EM registration uses; EM: ``(x, y)``). Affines compose
with the registration (:func:`registration_affine`) and are inverted to
resample any image into any frame (:func:`warp_into_frame`).
"""
from __future__ import annotations

import configparser
import contextlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage

from eyewire2_functional_analysis import registration
from eyewire2_functional_analysis.scanm.scanm_smp import SMP

SETUP_SCAN_WIDTH_UM = {1: 112.0, 2: 71.5, 3: 71.5}  # full-field scan width at zoom 1 (djimaging)

EM_VOXEL_NM = (16, 16, 40)
EM_TILE_SIZE = 4096  # nuc-finder tiling.tile_size_xy (MIP 0 px)
EM_TILE_OVERLAP = 64  # nuc-finder tiling.overlap
EM_TILE_STEP = EM_TILE_SIZE - EM_TILE_OVERLAP
_TILE_DIR_RE = re.compile(r"^r(\d{5})_c(\d{5})$")


# ---------------------------------------------------------------------------
# Affine helpers: 2x3 matrices A with  A @ [p0, p1, 1] -> [q0, q1]
# ---------------------------------------------------------------------------

def affine_from_function(fn) -> np.ndarray:
    """2x3 affine of a 2-D affine map `fn` ((n, 2) -> (n, 2)), read off three points."""
    q = np.asarray(fn(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])), dtype=float)
    return np.column_stack([q[1] - q[0], q[2] - q[0], q[0]])


def apply_affine(A: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    return pts @ A[:, :2].T + A[:, 2]


def compose_affines(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Affine of ``outer(inner(p))``."""
    return np.column_stack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2] + outer[:, 2]])


def invert_affine(A: np.ndarray) -> np.ndarray:
    L = np.linalg.inv(A[:, :2])
    return np.column_stack([L, -L @ A[:, 2]])


def frame_affine(origin_uv, res_um: float) -> np.ndarray:
    """Pixel ``(row, col)`` -> frame ``(u, v) = (origin_u + col*res, origin_v + row*res)``."""
    return np.array([[0.0, res_um, origin_uv[0]], [res_um, 0.0, origin_uv[1]]])


def registration_affine(reg: dict, direction: str, field: str | None = None) -> np.ndarray:
    """The 2p <-> EM registration (global, or global + per-field) as a 2x3 affine.

    2p coordinates are ``(temporal_nasal_pos_um, ventral_dorsal_pos_um)``, EM
    coordinates ``(em_x_um, em_y_um)`` -- see :func:`registration.map_coords`.
    """
    return affine_from_function(lambda p: registration.map_coords(p, reg, direction, field=field))


def warp_into_frame(image: np.ndarray, image_affine: np.ndarray, frame_aff: np.ndarray, out_shape,
                    order: int = 1, cval: float = np.nan) -> np.ndarray:
    """Resample `image` (placed by `image_affine`) onto the pixel grid of a frame.

    Both affines map their pixel ``(row, col)`` to the same coordinate space.
    Pixels outside `image` get `cval`.
    """
    out_to_in = compose_affines(invert_affine(image_affine), frame_aff)
    return ndimage.affine_transform(
        np.asarray(image, dtype=np.float32), out_to_in[:, :2], offset=out_to_in[:, 2],
        output_shape=tuple(out_shape), order=order, cval=cval, prefilter=False,
    )


# ---------------------------------------------------------------------------
# 2p scans
# ---------------------------------------------------------------------------

@dataclass
class Preparation:
    """Optic disc position and retina orientation of a wholemount (from the experiment .ini)."""
    od_xyz_um: tuple[float, float, float]
    orientation_deg: float
    eye: str
    setup_id: int


def read_preparation(ini_path: str) -> Preparation:
    cp = configparser.ConfigParser()
    cp.read(ini_path, encoding="latin-1")
    od = tuple(float(v) for v in cp["Preparation"]["string_prepWMOpticDiscPos"].split(";"))
    return Preparation(
        od_xyz_um=od,
        orientation_deg=float(cp["Preparation"]["uint8_prepWMOrient"]),
        eye=cp["Animal"]["string_eye"].strip(),
        setup_id=int(cp["Project"]["string_setupID"]),
    )


def stage_to_retina(relx_um, rely_um, rotation_deg: float, eye: str):
    """djimaging ``get_retinal_position``: stage offset from the optic disc -> ``(tn, vd)``."""
    rot = np.deg2rad(rotation_deg)
    relx_rot = relx_um * np.cos(rot) + rely_um * np.sin(rot)
    rely_rot = -relx_um * np.sin(rot) + rely_um * np.cos(rot)
    vd = -relx_rot
    if eye == "right":
        tn = rely_rot
    elif eye == "left":
        tn = -rely_rot
    else:
        raise ValueError(eye)
    return tn, vd


@dataclass
class Scan:
    name: str
    images: dict[int, np.ndarray]  # channel -> frame-mean image, raw getData(crop=True) axes
    pixel_size_um: float
    stage_xyz_um: tuple[float, float, float]
    zoom: float
    n_frames: int
    affine: np.ndarray = field(repr=False)  # pixel (row, col) -> retinal (tn, vd)

    @property
    def shape(self):
        return next(iter(self.images.values())).shape

    def outline_retina(self) -> np.ndarray:
        """Corners (closed polygon) of the scan in the retinal frame, shape (5, 2)."""
        n0, n1 = self.shape
        corners = np.array([[-0.5, -0.5], [-0.5, n1 - 0.5], [n0 - 0.5, n1 - 0.5], [n0 - 0.5, -0.5], [-0.5, -0.5]])
        return apply_affine(self.affine, corners)


def scan_affine(stage_x_um, stage_y_um, shape, pixel_size_um, prep: Preparation, angle_deg: float = 0.0):
    """Affine pixel ``(row, col)`` of a raw frame -> retinal ``(tn, vd)``.

    Raw frames are the transpose of the djimaging field images, whose axes
    (d1, d2) give the in-field stage offset ``(relx, rely) = (-d2, -d1)``
    (``RelativeRoiLocationWrtField``), with the centre at ``shape / 2``.
    """
    if angle_deg != 0:
        raise NotImplementedError(f"scan angle {angle_deg} deg")
    n0, n1 = shape

    def pix_to_retina(rc):
        rc = np.atleast_2d(rc)
        d1 = (rc[:, 1] - n1 / 2) * pixel_size_um  # field-image axis 0 == raw axis 1
        d2 = (rc[:, 0] - n0 / 2) * pixel_size_um
        relx = stage_x_um - prep.od_xyz_um[0] - d2
        rely = stage_y_um - prep.od_xyz_um[1] - d1
        return np.column_stack(stage_to_retina(relx, rely, prep.orientation_deg, prep.eye))

    return affine_from_function(pix_to_retina)


def load_scan(smp_path: str, prep: Preparation, channels=(0, 1)) -> Scan:
    """Load a raw ScanM xy recording, averaged over frames, and place it in the retinal frame."""
    f = SMP()
    with contextlib.redirect_stdout(io.StringIO()):
        f.loadSMH(smp_path, verbose=False)
        f.loadSMP(verbose=False)
    images = {}
    for ch in channels:
        d = np.asarray(f.getData(ch=ch, crop=True), dtype=np.float32)
        images[ch] = d.mean(axis=0) if d.ndim == 3 else d
    shape = next(iter(images.values())).shape
    zoom = float(f.get("Zoom"))
    pixel_size_um = SETUP_SCAN_WIDTH_UM[prep.setup_id] / shape[1] / zoom
    stage = tuple(float(f.get(k)) for k in ("XCoord_um", "YCoord_um", "ZCoord_um"))
    angle = float(f.get("Angle_deg"))
    return Scan(
        name=os.path.splitext(os.path.basename(smp_path))[0],
        images=images, pixel_size_um=pixel_size_um, stage_xyz_um=stage, zoom=zoom,
        n_frames=int(f.get("NumberOfFrames")),
        affine=scan_affine(stage[0], stage[1], shape, pixel_size_um, prep, angle_deg=angle),
    )


def normalize_image(img: np.ndarray, background_sigma_px: float | None = None, lo_pct=1.0, hi_pct=99.7):
    """Subtract a (smooth) background and scale to ~[0, 1] by percentiles (no clipping above 1)."""
    img = np.asarray(img, dtype=np.float32)
    if background_sigma_px:
        img = img - ndimage.gaussian_filter(img, background_sigma_px)
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, None)


def _feather_weight(shape) -> np.ndarray:
    n0, n1 = shape
    r = np.minimum(np.arange(n0) + 1, n0 - np.arange(n0))[:, None]
    c = np.minimum(np.arange(n1) + 1, n1 - np.arange(n1))[None, :]
    return np.minimum(r, c).astype(np.float32)


def mosaic_into_frame(images, affines, frame_aff, out_shape, order: int = 1) -> np.ndarray:
    """Feather-blend several placed images onto a frame grid (NaN where none covers)."""
    acc = np.zeros(out_shape, np.float64)
    wsum = np.zeros(out_shape, np.float64)
    for img, A in zip(images, affines):
        v = warp_into_frame(img, A, frame_aff, out_shape, order=order, cval=np.nan)
        w = warp_into_frame(_feather_weight(img.shape), A, frame_aff, out_shape, order=1, cval=0.0)
        ok = np.isfinite(v) & (w > 0)
        acc[ok] += (v * w)[ok]
        wsum[ok] += w[ok]
    out = np.full(out_shape, np.nan, np.float32)
    has = wsum > 0
    out[has] = acc[has] / wsum[has]
    return out


# ---------------------------------------------------------------------------
# EM tiles (nuc-finder output)
# ---------------------------------------------------------------------------

@dataclass
class EMTile:
    row: int
    col: int
    path: str
    slices: dict[str, int]  # z_name -> voxel z of the slice on disk (slices.json)

    @property
    def x_start(self) -> int:
        return self.col * EM_TILE_STEP

    @property
    def y_start(self) -> int:
        return self.row * EM_TILE_STEP

    def file(self, z_name: str, kind: str) -> str:
        return os.path.join(self.path, f"{z_name}_{kind}")

    def has(self, z_name: str) -> bool:
        return os.path.exists(self.file(z_name, "em.png")) and os.path.exists(self.file(z_name, "seg.npz"))


def list_em_tiles(tiles_dir: str) -> list[EMTile]:
    tiles = []
    for name in sorted(os.listdir(tiles_dir)):
        m = _TILE_DIR_RE.match(name)
        if not m:
            continue
        path = os.path.join(tiles_dir, name)
        slices = {}
        sj = os.path.join(path, "slices.json")
        if os.path.exists(sj):
            with open(sj) as fh:
                slices = {k: int(v["z"]) for k, v in json.load(fh).items()}
        tiles.append(EMTile(row=int(m.group(1)), col=int(m.group(2)), path=path, slices=slices))
    return tiles


def _block_reduce(a: np.ndarray, ds: int, how: str) -> np.ndarray:
    n0, n1 = (a.shape[0] // ds) * ds, (a.shape[1] // ds) * ds
    b = a[:n0, :n1].reshape(n0 // ds, ds, n1 // ds, ds)
    return b.mean(axis=(1, 3)) if how == "mean" else b.any(axis=(1, 3))


def _load_em_png(path: str) -> np.ndarray:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path))


def em_mosaic_affine(ds: int) -> np.ndarray:
    """Pixel ``(row, col)`` of a ``ds``-downsampled EM mosaic -> ``(em_x_um, em_y_um)`` (pixel centres)."""
    res = EM_VOXEL_NM[0] * ds / 1000
    return frame_affine((res / 2, res / 2), res)


def _paste(mosaic: np.ndarray, block: np.ndarray, tile: EMTile, ds: int):
    r0, c0 = tile.y_start // ds, tile.x_start // ds
    mosaic[r0:r0 + block.shape[0], c0:c0 + block.shape[1]] = block


def _mosaic_shape(tiles, ds):
    ny = max(t.y_start for t in tiles) // ds + EM_TILE_SIZE // ds
    nx = max(t.x_start for t in tiles) // ds + EM_TILE_SIZE // ds
    return ny, nx


def load_em_mosaic(tiles: list[EMTile], z_name: str = "zp050", ds: int = 32, n_workers: int = 8):
    """Block-averaged EM slice mosaic, ``(row=y, col=x)``; NaN where no tile/slice exists.

    `ds` must divide the tile step (4032) so tiles land on whole pixels; later
    tiles overwrite the 64 px overlap of earlier ones.
    Returns ``(mosaic, affine)`` with `affine` from :func:`em_mosaic_affine`.
    """
    assert EM_TILE_STEP % ds == 0, ds
    mosaic = np.full(_mosaic_shape(tiles, ds), np.nan, np.float32)
    tiles = [t for t in tiles if t.has(z_name)]

    def load(t):
        return t, _block_reduce(_load_em_png(t.file(z_name, "em.png")).T, ds, "mean")  # (x, y) -> (y, x)

    with ThreadPoolExecutor(n_workers) as ex:
        for t, block in ex.map(load, tiles):
            _paste(mosaic, block, t, ds)
    return mosaic, em_mosaic_affine(ds)


def load_seg_mask_mosaic(tiles: list[EMTile], seg_ids, z_names, ds: int = 32, n_workers: int = 4,
                         min_mtime: float | None = None, bbox_vox=None):
    """Where segments `seg_ids` are present, per slice, as ``ds``-downsampled boolean mosaics.

    A downsampled pixel is True if any of its ``ds x ds`` voxels belongs to
    one of `seg_ids`. Only tiles intersecting `bbox_vox` ``(x0, y0, x1, y1)``
    (MIP-0 voxels) are read. Slices whose seg file is older than `min_mtime`
    (POSIX seconds) are skipped. That is only needed when `seg_ids` stand in
    for other roots (e.g. past IDs); root IDs are immutable, so a listed ID
    found in an old slice is that same object, and old slices can only miss
    objects that were edited since.

    Returns ``(masks, skipped, found)``: ``{z_name: bool mosaic}``, a list of
    the ``(tile, z_name)`` pairs skipped for being too old, and the set of
    `seg_ids` that occur in at least one loaded slice.
    """
    assert EM_TILE_STEP % ds == 0, ds
    seg_ids = np.asarray(sorted(set(int(s) for s in seg_ids)), dtype=np.uint64)
    shape = _mosaic_shape(tiles, ds)  # same grid as load_em_mosaic on the same tiles
    if bbox_vox is not None:
        x0, y0, x1, y1 = bbox_vox
        tiles = [t for t in tiles if t.x_start < x1 and t.x_start + EM_TILE_SIZE > x0
                 and t.y_start < y1 and t.y_start + EM_TILE_SIZE > y0]
    masks = {z: np.zeros(shape, bool) for z in z_names}
    jobs, skipped = [], []
    for t in tiles:
        for z in z_names:
            if not t.has(z):
                continue
            if min_mtime is not None and os.path.getmtime(t.file(z, "seg.npz")) < min_mtime:
                skipped.append((t, z))
                continue
            jobs.append((t, z))

    def load(job):
        t, z = job
        seg = np.load(t.file(z, "seg.npz"))["arr_0"]
        # hash-based membership (np.isin sorts all 16M uint64 values, ~10x slower)
        codes, uniques = pd.factorize(seg.ravel())
        hit_u = np.isin(uniques, seg_ids)
        hit = hit_u[codes].reshape(seg.shape)
        return t, z, _block_reduce(hit.T, ds, "any"), uniques[hit_u]

    found = set()
    with ThreadPoolExecutor(n_workers) as ex:
        for t, z, block, ids in ex.map(load, jobs):
            r0, c0 = t.y_start // ds, t.x_start // ds
            sl = (slice(r0, r0 + block.shape[0]), slice(c0, c0 + block.shape[1]))
            masks[z][sl] |= block
            found.update(int(i) for i in ids)
    return masks, skipped, found
