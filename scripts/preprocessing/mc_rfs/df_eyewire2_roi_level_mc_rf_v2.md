# `df_eyewire2_roi_level_mc_rf_v2.parquet`

Mouse-cam (MC) movie receptive fields (RFs) of all ROIs in `df_eyewire2_roi_level_GCL{0..4}.parquet`, with separate ON
and OFF filters. One row per ROI. Join to the ROI tables on `experimenter, date, exp_num, field, roi_id`. Array columns
are stored as JSON lists. They are restored to numpy arrays by `data_loader.load_parquet_df`
(`data_loader.load_df_mc_rfs(file=data_loader.MC_RF_V2_FILE)`).

Produced by `scripts/preprocessing/mc_rfs/fit_mc_rfs.py` in eyewire2-functional-analysis. The earlier version
(`df_eyewire2_roi_level_mc_rf.parquet`: one linear filter per color channel, binned stimulus, penalty selected on the
test data) is documented in `df_eyewire2_roi_level_mc_rf.md`.

## Method

- **Stimulus**: the MC movie of the field (`mc` column), green and UV channels, at full resolution (56 x 56 pixels of
  12.5 um, i.e. 700 x 700 um), centered on the recording field.
- **ON / OFF inputs**: per pixel and channel, the movie is smoothed in time with a Gaussian (SD 1 frame = 33 ms), its
  frame-to-frame difference `d` is divided by the SD of `d` of the channel, and split into ON = `max(d, 0)`
  (brightening) and OFF = `max(-d, 0)` (darkening). This gives four inputs: green ON, UV ON, green OFF, UV OFF.
- **Response**: the positive part of the derivative of `mc_pp_trace`, sampled at the movie frame times (30 Hz).
- **Model**: group-lasso GLM `y ~ relu(X w + b)`. `X` is the input projected onto a separable cubic B-spline basis:
  15 functions over time lags from -1.2 s to +0.3 s, 28 x 28 over space (knot spacing ~28 um), and the 4 inputs, i.e.
  47,040 weights. The fit minimizes the MSE plus a group-lasso penalty on `w`: the sum, over the spatio-temporal basis
  functions and the two polarities, of the Euclidean norm of the (green, UV) weight pair. So ON and OFF filters are
  selected independently, and the penalty does not favor one color channel. The response is divided by its std. The
  solver is FISTA (accelerated proximal gradient with adaptive restart, JAX), which gives exact zeros.
- **Interpretation of the filters**: a filter on the ON (OFF) input is the response to a brightening (darkening) at
  that position and time lag, i.e. a step response. Positive weights excite the cell. A linear cell has opposite ON and
  OFF filters (e.g. an ON cell: ON positive, OFF negative); an ON-OFF cell has positive ON and OFF filters.
- **Data split**: training = the two training sequences (`train1` + `train2`, 2 x 54 five-second clips). Validation =
  every 10th training clip of each sequence (clips 10, 20, ..., 50 and 69, 79, ..., 109; 10 clips, 50 s). Test = the
  three repeats of the test sequence (`test1`-`test3`, 25 s each); the first 1.2 s of each repeat are skipped.
- **Penalty sweep and selection**: 7 penalties, log-spaced from 1e-3 to 1 relative to `alpha_max` (the smallest
  penalty that gives all-zero weights in the linear model, so with the ReLU it is only approximate), fitted from large
  to small, each warm-started from the previous one, on the training clips without the validation clips. The penalty
  with the best validation correlation is selected, and the model is refitted at that penalty on all training clips
  (warm-started from the selected fit). The test data is not used for any choice.
- **RF description**: the STRF of each filter is split into an sRF and a tRF by SVD (rank 1). The sRFs of the green and
  UV filter of each polarity are fitted jointly with a difference of Gaussians (DoG), with a soft penalty on the
  distance between the green and UV centers and a center prior that is flat within 100 um of the window center
  (= field center) and falls off like a Gaussian with SD 50 um beyond. Filters removed entirely by the penalty have
  NaN sRF, tRF and DoG parameters.

## Validation path (arrays with one entry per penalty)

- **mc_rf_alphas**: Penalties relative to `alpha_max`, shape `(7,)`.
- **mc_rf_val_cc**: Validation correlation between prediction and response, shape `(7,)`. NaN if the prediction is
  constant, e.g. a ReLU that is always off.
- **mc_rf_frac_nonzero**: Fraction of basis weights that are not exactly zero, shape `(7,)`.
- **mc_rf_n_iter**, **mc_rf_converged**, **mc_rf_opt_res**: FISTA iterations, False if the fit ran to the maximum
  number of iterations, and final optimality residual (relative to `alpha_max`), shape `(7,)`.

## Selected penalty and final model

- **mc_rf_best_alpha_idx**: Index of the selected penalty, or -1 if no penalty gave a valid validation correlation.
  In that case all test and RF columns are NaN.
- **mc_rf_best_alpha**, **mc_rf_best_val_cc**: Selected penalty and its validation correlation.
- **mc_rf_refit_n_iter**, **mc_rf_refit_converged**, **mc_rf_refit_frac_nonzero**: Refit on all training clips.
- **mc_rf_test_cc**: Test correlation of the refitted model, averaged over the 3 repeats (unbiased: the test data was
  not used for any choice).
- **mc_rf_test_cc_repeats**: Same per repeat, shape `(3,)`.
- **mc_rf_test_mse**: Test MSE, in the raw units of the response (not comparable across ROIs).
- **mc_test_reliability**: Mean correlation between the three test repeats of the response (same frames as the test
  correlation). A property of the response, not of the model.
- **mc_rf_test_cc_norm**: `mc_rf_test_cc / sqrt(mc_test_reliability)`: the test correlation relative to that of a
  model that predicts the repeat-averaged response perfectly (about 1). NaN if the reliability is not positive.

## RFs (per filter `{f}` = `green_on`, `uv_on`, `green_off`, `uv_off`)

sRF, tRF and DoG amplitudes are flipped so that the fitted DoG center is positive, i.e. the tRF carries the sign of the
center: positive = the cell is excited by brightening (ON filters) or darkening (OFF filters) in the RF center.
The sRF scaled by the tRF approximates the STRF of the filter in units of the response per unit of the input.

- **mc_rf_{f}_srf**: sRF, shape `(56, 56)` `(y, x)` in stimulus (movie) pixel coordinates, not rotated or mirrored
  into retinal coordinates.
- **mc_rf_{f}_trf**: tRF, normalized to a maximum absolute value of 1, shape `(46,)`.
- **mc_rf_trf_t0**, **mc_rf_trf_dt**: Time of the first tRF sample (-1.2 s) and the sampling interval (1/30 s).
  Negative times are stimulus frames before the response.
- **mc_rf_pixel_size_um**: sRF pixel size (12.5 um).
- **mc_rf_{f}_svd_ev**: Fraction of the STRF variance explained by the rank-1 (sRF x tRF) approximation.
- **mc_rf_{f}_dog_polarity**: Sign of the DoG center in the unflipped sRF, where the SVD makes the sRF peak positive.
  -1 means the sRF was flipped.
- **mc_rf_{f}_dog_amp**: Center peak amplitude (positive after the flip).
- **mc_rf_{f}_dog_x0**, **mc_rf_{f}_dog_y0**: Center position in pixels. (0, 0) is the center of the top-left pixel;
  the window center is (27.5, 27.5).
- **mc_rf_{f}_dog_sx**, **mc_rf_{f}_dog_sy**, **mc_rf_{f}_dog_theta**: Center Gaussian sigmas (pixels) and angle
  (radians).
- **mc_rf_{f}_dog_amp_s**: Surround peak amplitude (opposite sign to the center).
- **mc_rf_{f}_dog_sx_s**, **mc_rf_{f}_dog_sy_s**: Surround sigmas (pixels). The surround is concentric with the center
  and has the same angle and aspect ratio.
- **mc_rf_{f}_dog_surround_ratio**: Surround / center sigma ratio `k` (between 2 and 10).
- **mc_rf_{f}_dog_surround_rel_amp**: Surround / center peak ratio `w` (between 0 and 1). The relative surround volume
  is `w k^2`.
- **mc_rf_{f}_dog_r2**: Explained variance of the DoG fit of this filter's sRF.

## ON / OFF summary (per color channel `{ch}` = `green`, `uv`)

- **mc_rf_{ch}_lin_frac**: `|k_on - k_off|^2 / (|k_on - k_off|^2 + |k_on + k_off|^2)` of the full STRFs of the ON and
  OFF filter: 1 = linear (ON = -OFF), 0.5 = only one polarity, 0 = symmetric ON-OFF (ON = OFF).
