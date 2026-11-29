"""Mouse-cam (MC) receptive fields of all 2P ROIs, v2: ON and OFF filters at full stimulus resolution.

Per ROI, a GLM ``y ~ relu(X w + b)`` is fitted on the separable B-spline basis (t x y x x x input) of the MC movie, with
a group-lasso penalty, for every penalty of ``ALPHAS`` (relative to the smallest penalty giving an all-zero RF, large to
small, warm-started; ``receptive_fields_glm.fit_group_lasso_path``, based on the GLM of RFEst
(https://github.com/berenslab/RFEst) as extended in djimaging). All ROIs of a field are fitted jointly (up to
``--batch-size``), which is much faster on a GPU than one by one and gives the same fits up to floating point noise.

Changes from v1 (``df_eyewire2_roi_level_mc_rf.parquet``, still used by the RF plots):

- **ON / OFF inputs**: the model input is the rectified temporal derivative of the movie
  (``receptive_fields.onoff_stim``): per pixel and channel, brightening (ON) and darkening (OFF), so there are four
  inputs (green ON, UV ON, green OFF, UV OFF) and four filters. A linear cell has opposite ON and OFF filters, an ON-OFF
  cell filters of the same sign, which a single linear filter cannot express. A group is the (green, UV) pair of one
  spatio-temporal basis function of one polarity, so ON and OFF filters are selected independently and the penalty
  does not favor one color channel.
- **Full resolution**: no spatial binning (56 x 56 pixels of 12.5 um) and ``DF_S = 28`` spatial B-splines per axis
  (knot spacing ~28 um; v1: 28 x 28 pixels, 14 B-splines, ~61 um). The smallest representable 2-sigma RF center is
  ~70 um in diameter (v1: ~155 um).
- **Penalty selection on a validation set**: ``VAL_EVERY``-th training clip of each training sequence is held out; the
  path is fitted on the other training clips, the penalty with the best validation correlation is selected and the
  model is refitted at that penalty on all training clips (warm-started). The test sequence is not used for any
  choice, so the test correlation is an unbiased estimate (v1 selected the penalty on the test data).
- **Response reliability**: correlation between the test repeats and the test correlation normalized by it.
- **DoG center prior**: flat within ``CENTER_PRIOR_RADIUS_UM`` of the window center (= field center), Gaussian fall-off
  (SD ``CENTER_PRIOR_SD_UM``) beyond (v1: Gaussian with SD 100 um centered on the window).

Response: positive gradient of ``mc_pp_trace`` at the movie frame times, divided by its train std for the fit. Each
filter's STRF is split into sRF and tRF (SVD); the sRFs of the green and UV filter of each polarity are fitted jointly
with a DoG (``receptive_fields.fit_srfs``).

The output is one row per ROI, written to the data-2p folder of the shared eyewire2-data (Hugging Face) folder as
``df_eyewire2_roi_level_mc_rf_v2.parquet`` and documented in ``df_eyewire2_roi_level_mc_rf_v2.md`` (copied next to
the parquet).

Memory: the design matrix has 15 x 28 x 28 x 4 = 47,040 features. All frames: ~3.5 GB (host); training frames:
~3 GB (device). Only one design matrix is on the device: the path fits use it with the validation rows masked out, the
refit all its rows. GEMM autotuning may briefly need a copy of it (another ~3 GB). Lower ``--batch-size`` if the GPU
still runs out of memory. The paths are cached per ROI until the refit is done, so re-running after a crash in the
refit does not fit them again.

Usage (one job per field, then merge)::

    python fit_mc_rfs.py --field GCL0        # fit (results cached per ROI, re-running resumes)
    python fit_mc_rfs.py --merge             # write the parquet once all fields are done

``plot_mc_rfs.py`` plots example RFs and summaries for QC. Without ``--field`` and ``--merge``, all fields are fitted
and then merged. ``--max-rois``, ``--roi-ids`` and ``--num-iters`` are for quick tests (they change the settings key, i.e. the cache).
"""
import argparse
import os

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--field', action='append', help='Field(s) to fit, e.g. GCL0 (default: all).')
parser.add_argument('--merge', action='store_true', help='Only merge the cached results into the parquet.')
parser.add_argument('--data-2p', default=None, help='data-2p folder (default: data_loader.DATA_2P).')
parser.add_argument('--out-dir', default=None, help='Output folder (default: the data-2p folder).')
parser.add_argument('--n-cpus', type=int, default=None, help='Limit the number of CPU threads.')
parser.add_argument('--batch-size', type=int, default=32,
                    help='Max. number of ROIs of a field fitted jointly (lower it if the GPU runs out of memory).')
parser.add_argument('--max-rois', type=int, default=None, help='Only fit the first N ROIs per field (for tests).')
parser.add_argument('--roi-ids', default=None, help='Only fit these ROI ids, comma-separated (for tests).')
parser.add_argument('--num-iters', type=int, default=5000, help='Max. FISTA iterations per penalty (5000).')
args = parser.parse_args()

if args.n_cpus:
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = str(args.n_cpus)
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.n_cpus])

# GEMM autotuning allocates scratch copies of the operands (here ~3 GB for the design matrix) and fails when the GPU is
# nearly full; the default heuristics are fine for these matmuls.
os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_autotune_level=0'

import hashlib  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eyewire2_functional_analysis import data_loader, io, receptive_fields as rf  # noqa: E402
from eyewire2_functional_analysis import receptive_fields_glm as glm  # noqa: E402
from eyewire2_functional_analysis.stimulus import mouse_cam as mc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_2P = args.data_2p or data_loader.DATA_2P
MC_ARRAY_DIR = os.path.join(DATA_2P, 'stimuli', 'mouse_cam_movies', 'mc_arrays')
OUT_DIR = args.out_dir or DATA_2P  # next to the ROI tables, where data_loader.load_df_mc_rfs reads it
CACHE_DIR = os.path.join(HERE, 'results', 'cache_v2')
OUT_NAME = data_loader.MC_RF_V2_FILE.removesuffix('.parquet')
KEY_COLS = ['experimenter', 'date', 'exp_num', 'field', 'roi_id']

# Stimulus: ON / OFF inputs (all ON channels, then all OFF channels; see rf.onoff_stim)
BIN_XY = 1
PIXEL_SIZE_UM = mc.MC_PIXEL_SIZE_UM * BIN_XY
SMOOTH_SD_FRAMES = 1.  # Gaussian smoothing in time before the derivative (33 ms), so frame noise is not rectified
POLARITIES = ('on', 'off')
FILTERS = tuple(f'{ch}_{pol}' for pol in POLARITIES for ch in mc.MC_CHANNELS)  # order of the input channels
DT_FRAME = 1. / mc.MC_FRAME_RATE_HZ
DUR_PAST_S, DUR_FUTURE_S = 1.2, 0.3
DF_T, DF_S = 15, 28

# Data split: validation = every VAL_EVERY-th clip of each training sequence (5 + 5 clips), test = the test repeats
TRAIN_BLOCKS = ('train1', 'train2')
TEST_BLOCKS = ('test1', 'test2', 'test3')
VAL_EVERY = 10

# Group-lasso path: penalties relative to alpha_max, large to small; groups = the (green, UV) pair of one
# spatio-temporal basis function of one polarity (the input channel is the last feature axis)
ALPHAS = np.logspace(-3, 0, 7)
GROUP_SIZE = len(mc.MC_CHANNELS)
PRECONDITION = 'jacobi'
EPS_MEAN = 1e-3
FISTA_KW = dict(num_iters=args.num_iters, gtol=1e-3, tolerance=3)

# sRF fit: DoG per channel, green and UV of one polarity jointly; center prior flat within CENTER_PRIOR_RADIUS_UM of
# the window center (= field center) with a Gaussian fall-off beyond; soft penalty on the green-UV center distance
SRF_FIT_KIND = 'dog'
CENTER_PRIOR_RADIUS_UM, CENTER_PRIOR_SD_UM = 100., 50.
CENTER_PRIOR_WEIGHT, COUPLING_WEIGHT = 0.05, 0.05
SIGMA_INIT_UM = (25., 60.)
DOG_PARAMS = ('amp', 'polarity', 'x0', 'y0', 'sx', 'sy', 'theta', 'r2', 'amp_s', 'sx_s', 'sy_s', 'surround_ratio',
              'surround_rel_amp')

SETTINGS_KEY = hashlib.md5(repr((
    BIN_XY, SMOOTH_SD_FRAMES, DUR_PAST_S, DUR_FUTURE_S, TRAIN_BLOCKS, TEST_BLOCKS, VAL_EVERY, DF_T, DF_S,
    list(ALPHAS), GROUP_SIZE, PRECONDITION, EPS_MEAN, sorted(FISTA_KW.items()), SRF_FIT_KIND, CENTER_PRIOR_RADIUS_UM,
    CENTER_PRIOR_SD_UM, CENTER_PRIOR_WEIGHT, COUPLING_WEIGHT, SIGMA_INIT_UM, args.max_rois, 'v2')).encode()).hexdigest()[:8]

blocks = mc.get_frame_blocks()
clips = np.repeat(np.arange(mc.MC_N_CLIPS), mc.MC_N_FRAMES_PER_CLIP)
val_clips = [c for b in TRAIN_BLOCKS for c in range(*mc.MC_BLOCKS[b])
             if (c - mc.MC_BLOCKS[b][0]) % VAL_EVERY == VAL_EVERY // 2]
train_idxs = np.where(np.isin(blocks, TRAIN_BLOCKS))[0]  # all training frames (refit)
val_idxs = train_idxs[np.isin(clips[train_idxs], val_clips)]
fit_idxs = train_idxs[~np.isin(clips[train_idxs], val_clips)]  # training frames without validation (path)
fit_rows = np.isin(train_idxs, fit_idxs)  # the fit frames as rows of the training design matrix
test_idxs = np.stack([np.where(blocks == b)[0] for b in TEST_BLOCKS])  # (3 repeats, n_frames_per_repeat)
shifts, rf_time = rf.get_rf_shifts(DT_FRAME, DUR_PAST_S, DUR_FUTURE_S)
n_eval_skip = int(np.sum(rf_time <= 0))  # the prediction needs the stimulus history


def cache_path(row):
    return os.path.join(CACHE_DIR, SETTINGS_KEY, f'{row.date}_{row.exp_num}_{row.field}_{row.roi_id}.pkl')


def paths_cache_path(row):
    """Group-lasso path of one ROI, kept until its final result is cached."""
    return os.path.join(CACHE_DIR, SETTINGS_KEY, 'paths', os.path.basename(cache_path(row)))


PATH_KEYS = ('path_weights', 'path_intercepts', 'path_infos')


def write_pickle(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(obj, f)
    os.replace(path + '.tmp', path)


def get_response(row):
    """Positive-gradient response at the movie frame times."""
    tracetime = row.mc_pp_trace_t0 + np.arange(row.mc_pp_trace.size) * row.mc_pp_trace_dt
    return rf.compute_response(row.mc_pp_trace, tracetime, mc.get_frame_times(row.mc_triggertimes), kind='gradient')


def colwise_cc(a, b):
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sum(a * b, axis=0) / np.sqrt(np.sum(a ** 2, axis=0) * np.sum(b ** 2, axis=0))


def repeat_reliability(resp):
    """Mean correlation between all pairs of repeats ``resp`` ``(n_repeats, n_t)``."""
    cc = np.corrcoef(resp)
    return float(np.nanmean(cc[np.triu_indices(len(resp), 1)]))


def describe_strf(strf):
    """sRF / tRF per filter (SVD), a DoG fit of the green and UV sRFs of each polarity, and the linear fraction per
    color channel. sRF, tRF and the DoG amplitudes are flipped such that the fitted center is positive, i.e. the tRF
    carries the polarity of the center. Filters that are all zero (removed by the penalty) get NaNs."""
    split = {f: rf.split_strf(strf[..., i]) for i, f in enumerate(FILTERS)}
    nan_params = {k: np.nan for k in DOG_PARAMS}
    out = {}
    for pol in POLARITIES:
        fs = [f'{ch}_{pol}' for ch in mc.MC_CHANNELS]
        valid = [f for f in fs if np.all(np.isfinite(split[f][0]))]
        params = {f: nan_params for f in fs}
        if valid:
            _, ps = rf.fit_srfs(np.stack([split[f][0] for f in valid]), kind=SRF_FIT_KIND,
                                center_prior_sd=CENTER_PRIOR_SD_UM / PIXEL_SIZE_UM,
                                center_prior_radius=CENTER_PRIOR_RADIUS_UM / PIXEL_SIZE_UM,
                                center_prior_weight=CENTER_PRIOR_WEIGHT, coupling_weight=COUPLING_WEIGHT,
                                sigma_init=tuple(s / PIXEL_SIZE_UM for s in SIGMA_INIT_UM))
            params.update(zip(valid, ps))
        for f in fs:
            p = params[f]
            sign = -1. if p['polarity'] == -1 else 1.
            p = dict(p, amp=sign * p['amp'], amp_s=sign * p['amp_s'])
            out.update({f'mc_rf_{f}_srf': sign * split[f][0], f'mc_rf_{f}_trf': sign * split[f][1],
                        f'mc_rf_{f}_svd_ev': split[f][2], **{f'mc_rf_{f}_dog_{k}': float(p[k]) for k in DOG_PARAMS}})
    for ch in mc.MC_CHANNELS:  # 1: linear (ON = -OFF), 0.5: one polarity only, 0: symmetric ON-OFF (ON = OFF)
        k_on, k_off = strf[..., FILTERS.index(f'{ch}_on')], strf[..., FILTERS.index(f'{ch}_off')]
        lin, sym = np.sum((k_on - k_off) ** 2), np.sum((k_on + k_off) ** 2)
        out[f'mc_rf_{ch}_lin_frac'] = float(lin / (lin + sym)) if lin + sym > 0 else np.nan
    return out


def fit_paths(batch, x_train):
    """Group-lasso paths on the training frames without the validation clips (rows ``fit_rows`` of ``x_train``)."""
    y = np.stack([r['response'][train_idxs] for r in batch], axis=1).astype(np.float64)
    y_std = np.array([r['y_std'] for r in batch])
    weights, intercepts, infos = glm.fit_group_lasso_path(
        x_train, y / y_std, ALPHAS, group_size=GROUP_SIZE, precondition=PRECONDITION, eps_mean=EPS_MEAN,
        rows=fit_rows, **FISTA_KW)
    for r, item in enumerate(batch):
        item.update(path_weights=weights[r], path_intercepts=intercepts[r],
                    path_infos=sorted(infos[r], key=lambda d: d['alpha_idx']))
        write_pickle(paths_cache_path(item['row']), {k: item[k] for k in PATH_KEYS})


def select_and_refit(batch, x_train, feats):
    """Penalty with the best validation correlation per ROI, refitted on all training frames."""
    for item in batch:
        pred = glm.predict(feats[val_idxs], item['path_weights'], item['path_intercepts']) * item['y_std']
        cc = colwise_cc(pred, item['response'][val_idxs][:, None])  # (n_alphas,), NaN if the prediction is constant
        item['val_cc'] = cc
        item['best'] = int(np.nanargmax(cc)) if np.any(np.isfinite(cc)) else -1
    best = np.array([max(item['best'], 0) for item in batch])
    y = np.stack([item['response'][train_idxs] for item in batch], axis=1).astype(np.float64)
    y_std = np.array([item['y_std'] for item in batch])
    w0 = np.stack([item['path_weights'][b] for item, b in zip(batch, best)])
    b0 = np.array([item['path_intercepts'][b] for item, b in zip(batch, best)])
    weights, intercepts, infos = glm.refit(x_train, y / y_std, w0, b0, ALPHAS[best], group_size=GROUP_SIZE,
                                           precondition=PRECONDITION, **FISTA_KW)
    for r, item in enumerate(batch):
        item.update(weights=weights[r], intercept=intercepts[r], refit_info=infos[r])


def evaluate(item, feats, bases):
    """Test scores and the RF of the refitted model of one ROI. Returns (row dict, cache extras)."""
    best, y_std = item['best'], item['y_std']
    resp = np.stack([item['response'][idxs] for idxs in test_idxs])[:, n_eval_skip:]  # (3, n_t)
    pred = np.stack([glm.predict(feats[idxs], item['weights'][None], np.atleast_1d(item['intercept']))[:, 0]
                     for idxs in test_idxs])[:, n_eval_skip:] * y_std  # (3, n_t)
    cc = colwise_cc(pred.T, resp.T)  # per repeat
    valid = best >= 0 and np.any(np.isfinite(cc))
    cc_mean = float(np.nanmean(cc)) if valid else np.nan
    reliability = repeat_reliability(resp)
    strf = rf.basis_to_strf(item['weights'][None] * y_std, *bases)[0]
    if not valid:
        strf = np.full_like(strf, np.nan)
    infos = item['path_infos']
    out = dict(
        mc_rf_alphas=ALPHAS.copy(), mc_rf_val_cc=item['val_cc'],
        mc_rf_frac_nonzero=np.mean(item['path_weights'] != 0, axis=1),  # FISTA gives exact zeros
        mc_rf_n_iter=np.array([d['n_iter'] for d in infos]),
        mc_rf_converged=np.array([d['stop'] != 'maxiter_stop' for d in infos]),
        mc_rf_opt_res=np.array([d.get('res', np.nan) for d in infos]),
        mc_rf_best_alpha_idx=best, mc_rf_best_alpha=ALPHAS[best] if best >= 0 else np.nan,
        mc_rf_best_val_cc=item['val_cc'][best] if best >= 0 else np.nan,
        mc_rf_refit_n_iter=item['refit_info']['n_iter'],
        mc_rf_refit_converged=item['refit_info']['stop'] != 'maxiter_stop',
        mc_rf_refit_frac_nonzero=float(np.mean(item['weights'] != 0)),
        mc_rf_test_cc=cc_mean, mc_rf_test_cc_repeats=cc,
        mc_rf_test_mse=float(np.mean((pred - resp) ** 2)) if valid else np.nan,
        mc_test_reliability=reliability,
        mc_rf_test_cc_norm=cc_mean / np.sqrt(reliability) if valid and reliability > 0 else np.nan,
        mc_rf_trf_t0=float(rf_time[0]), mc_rf_trf_dt=DT_FRAME, mc_rf_pixel_size_um=PIXEL_SIZE_UM,
        **describe_strf(strf))
    extras = dict(weights=item['weights'], intercept=item['intercept'], y_std=y_std,
                  path_weights=item['path_weights'], path_intercepts=item['path_intercepts'], path_infos=infos,
                  refit_info=item['refit_info'])
    return out, extras


def fit_field(df_field):
    if args.roi_ids:
        df_field = df_field[df_field.roi_id.isin([int(r) for r in args.roi_ids.split(',')])]
    if args.max_rois:
        df_field = df_field.iloc[:args.max_rois]
    todo = [row for _, row in df_field.iterrows() if not os.path.exists(cache_path(row))]
    print(f'{df_field.field.iloc[0]}: {len(df_field) - len(todo)}/{len(df_field)} ROIs cached', flush=True)
    if not todo:
        return
    t0 = time.time()
    stim = rf.onoff_stim(mc.load_mc_movie(df_field.mc.iloc[0], MC_ARRAY_DIR, bin_xy=BIN_XY), SMOOTH_SD_FRAMES)
    bases = (rf.bspline_basis(shifts.size, DF_T), rf.bspline_basis(stim.shape[1], DF_S),
             rf.bspline_basis(stim.shape[2], DF_S))
    feats = rf.compute_basis_features(stim, shifts, *bases)  # (n_frames, n_features) float32
    del stim
    print(f'  features {feats.shape} ({feats.nbytes / 1e9:.1f} GB) in {time.time() - t0:.0f} s', flush=True)

    items = []
    for row in todo:
        response = get_response(row)
        item = dict(row=row, response=response, y_std=float(response[train_idxs].std()))
        if os.path.exists(paths_cache_path(row)):
            with open(paths_cache_path(row), 'rb') as f:
                item.update(pickle.load(f))
        items.append(item)
    n_cached = sum('path_weights' in item for item in items)
    if n_cached:
        print(f'  paths of {n_cached}/{len(items)} ROIs cached', flush=True)

    def to_batches(its):
        return [its[i:i + args.batch_size] for i in range(0, len(its), args.batch_size)]

    # one design matrix on the device for paths (validation rows masked out) and refit
    x = glm.to_device(feats[train_idxs])
    for batch in to_batches([item for item in items if 'path_weights' not in item]):
        t0 = time.time()
        fit_paths(batch, x)
        print(f'  paths of {len(batch)} ROIs in {time.time() - t0:.0f} s', flush=True)
    for batch in to_batches(items):
        t0 = time.time()
        select_and_refit(batch, x, feats)
        for item in batch:
            out, extras = evaluate(item, feats, bases)
            write_pickle(cache_path(item['row']), dict(key=dict(item['row'][KEY_COLS]), row=out, **extras))
            if os.path.exists(paths_cache_path(item['row'])):
                os.remove(paths_cache_path(item['row']))
            print(f'  ROI {item["row"].roi_id}: alpha idx {out["mc_rf_best_alpha_idx"]}, val cc '
                  f'{out["mc_rf_best_val_cc"]:.3f}, test cc {out["mc_rf_test_cc"]:.3f} '
                  f'(reliability {out["mc_test_reliability"]:.2f})', flush=True)
        print(f'  refit + evaluation of {len(batch)} ROIs in {time.time() - t0:.0f} s', flush=True)


def merge(df_rois):
    missing = [f'{r.field} {r.roi_id}' for _, r in df_rois.iterrows() if not os.path.exists(cache_path(r))]
    if missing:
        raise FileNotFoundError(f'{len(missing)} ROIs not fitted yet (settings {SETTINGS_KEY}), e.g. {missing[:5]}')
    rows = []
    for _, r in df_rois.iterrows():
        with open(cache_path(r), 'rb') as f:
            rows.append(dict(r[KEY_COLS], **pickle.load(f)['row']))
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f'{OUT_NAME}.parquet')
    io.serialize_numpy_arrays(df).to_parquet(out_path, engine='fastparquet', index=False)
    shutil.copy(os.path.join(HERE, f'{OUT_NAME}.md'), os.path.join(OUT_DIR, f'{OUT_NAME}.md'))
    print(f'Wrote {out_path}: {df.shape[0]} ROIs x {df.shape[1]} columns')


if __name__ == '__main__':
    df_rois = data_loader.load_df_rois(DATA_2P).reset_index(drop=True)
    print(f'Settings key {SETTINGS_KEY}, {len(df_rois)} ROIs; {len(fit_idxs)} fit, {len(val_idxs)} validation, '
          f'{len(train_idxs)} train (refit), {test_idxs.size} test frames', flush=True)
    if not args.merge:
        fields = args.field or list(df_rois.field.unique())
        for field in fields:
            fit_field(df_rois[df_rois.field == field])
    if args.merge or not args.field:
        merge(df_rois)
