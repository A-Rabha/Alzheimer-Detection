# Acoustic eGeMAPS + ADR baseline

This directory implements the acoustic-only baseline described in Section 4.1
of the included ADReSSo paper. It covers:

- AD versus CN classification with a decision tree (DT) and linear SVM.
- MMSE regression with DT, RBF SVR, random forest (RF), and Gaussian process
  regression (GP).
- No linguistic, transcript, ASR, demographic, or test-label features.

The pipeline has been executed on this checkout. It reproduces the method at
the level possible from the publications, but it does **not** reproduce every
reported score exactly. The paper omits several necessary implementation
details, uses MATLAB R2019a rather than scikit-learn, and three of its 166
training WAVs are missing locally.

## Implemented pipeline

1. Read the 163 locally complete training cases and 71 test cases by subject
   ID. Exclude `adrso024`, `adrso056`, and `adrso078`, whose labels and
   segmentation files exist but whose WAVs are absent.
2. Mix stereo recordings down to mono.
3. Extract the 88 openSMILE eGeMAPSv01b functionals over non-overlapping
   100 ms windows. This produced 123,997 training frames and 51,620 test
   frames, all finite and with a consistent schema.
4. Scale every eGeMAPS dimension to `[-1, 1]` using training frames only. This
   approximates MATLAB neural-network input processing; the ADReSSo paper does
   not state its SOM preprocessing.
5. Fit a deterministic one-dimensional `1 x C` self-organising map (SOM) to
   the training frames, never to test frames. Search
   `C = 5, 10, ..., 100`, the grid specified in ADR reference [12]. Each SOM
   uses seed 2021, the full pool of 123,997 training frames, and 20,000 random
   training updates. The publications do not report the SOM topology, seed, or
   training schedule, so these are explicit reproduction settings rather than
   claimed original settings.
6. Map each recording's ordered frames to their best-matching SOM units and
   form its `C + 2` ADR vector:

   - `C` L1-normalised SOM-unit occupancy counts;
   - mean of the first differences of the ordered unit-index sequence;
   - standard deviation of those first differences.

   The original ADR also had a duration histogram. It is redundant here
   because all frames have the same 100 ms duration. This `C + 2` form is also
   described by the later ADReSS-M baseline.
7. Select model/SOM settings only from leave-one-subject-out (LOSO)
   cross-validation on the training set. Fit the selected model on all usable
   training cases, then evaluate it once on the 71-case test set.

The SOM representation is fitted once on all training frames before LOSO, as
is typical of the published baseline workflow. Therefore the LOSO numbers are
"published-style" model-selection estimates, not a strictly nested estimate
in which the unsupervised SOM is retrained 163 times.

## Model settings

Classification:

- DT: `min_samples_leaf` searched over integers 1 through 20.
- SVM: linear kernel; `C` searched over 0.1, 0.2, ..., 1.0. Scikit-learn's
  libsvm solver uses an SMO-style algorithm.

MMSE regression:

- DT/CART: `min_samples_leaf=20`, squared-error criterion.
- SVR: RBF kernel, `C=0.1`, `gamma="scale"`.
- RF: 100 regression trees. The paper does not report the forest size or
  other RF defaults.
- GP: squared-exponential/RBF covariance with an estimated constant amplitude
  and white-noise term. The paper does not report its fitted kernel or noise
  defaults.

ADR vectors are not additionally standardised before these estimators, because
the paper does not say that model-level standardisation was applied. The CLI
offers `--scale-model-input` for a separately labelled sensitivity experiment.
MMSE predictions are not clipped; `--clip-mmse` is also available as an
explicit sensitivity option.

## Final selected settings

All selections below were made from the 163-case training LOSO results:

| Task | Model | SOM C | Model parameter | LOSO metric |
|---|---:|---:|---:|---:|
| AD/CN | DT | 25 | leaf size 19 | accuracy 72.39% |
| AD/CN | SVM | 45 | C = 0.7 | accuracy 58.90% |
| MMSE | DT | 30 | leaf size 20 | RMSE 6.8680 |
| MMSE | SVR | 5 | C = 0.1 | RMSE 7.6224 |
| MMSE | RF | 35 | 100 trees | RMSE 6.8435 |
| MMSE | GP | 15 | squared exponential | RMSE 6.8777 |

## Test results and paper comparison

Classification (higher accuracy is better):

| Model | Paper CV | Our LOSO | Paper test | Our test | Our confusion matrix `[[TN,FP],[FN,TP]]` |
|---|---:|---:|---:|---:|---:|
| DT | 78.92% | 72.39% | 60.56% | **64.79%** | `[[26,10],[15,20]]` |
| SVM | 69.28% | 58.90% | 64.79% | **64.79%** | `[[24,12],[13,22]]` |

The SVM test accuracy happens to match the paper at 46/71 correct, but its LOSO
accuracy and individual predictions do not establish an exact reproduction.

MMSE regression (lower RMSE is better):

| Model | Paper CV RMSE | Our LOSO RMSE | Paper test RMSE | Our test RMSE | Our MAE | Our Pearson r |
|---|---:|---:|---:|---:|---:|---:|
| DT | 6.88 | 6.8680 | 6.47 | **7.5320** | 5.7599 | 0.0661 |
| SVR | 6.96 | 7.6224 | 6.09 | **6.6537** | 5.0952 | 0.4308 |
| RF | 7.89 | 6.8435 | 8.18 | **6.6314** | 5.4744 | 0.1840 |
| GP | 6.71 | 6.8777 | 6.81 | **6.2476** | 5.2069 | 0.3204 |

These are valid results for the documented implementation, not proof that the
paper is wrong. Exact score matching is not currently possible because:

- The local training set has 163 WAVs rather than the paper's 166.
- The ADReSSo paper does not specify the SOM cluster count, topology,
  initialisation, scaling, update schedule, random seed, or exact openSMILE
  configuration/version.
- Stereo handling is not specified; this implementation uses mono mixdown.
- RF settings and GP kernel/noise fitting details are omitted.
- MATLAB R2019a model defaults and randomisation are not bit-equivalent to
  scikit-learn 0.24.2 and MiniSom 2.3.1.

No settings were chosen by looking at the test results. Now that the test
scores have been observed, future method changes should be evaluated with
nested/repeated training-only validation, not selected according to improved
performance on these 71 test subjects.

## Files

- `extract_features.py`: builds the subject manifest and incremental eGeMAPS
  caches.
- `acoustic_adr.py`: SOM fitting, frame assignment, and ADR construction.
- `run_experiment.py`: LOSO search, final model fitting, test evaluation, and
  paper comparison.
- `configs/FrameModeFunctionals_100ms.conf.inc`: fixed 100 ms openSMILE
  functional windows.
- `tests/`: ADR, manifest, determinism, and model-setting tests.
- `artifacts/egemaps_100ms/`: cached frame features and manifest.
- `artifacts/results/results.json`: complete final configuration and metrics.
- `artifacts/results/cv_search.csv`: every training LOSO candidate.
- `artifacts/results/test_predictions.csv`: subject-level predictions.
- `artifacts/results/paper_comparison.csv`: direct metric comparison.
- `artifacts/results/adr/`: cached ADR matrices and SOM codebooks.

Generated artifacts are intentionally ignored by `.gitignore`; retain them
locally or archive them separately when needed.

## Re-running

From the dataset root:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r baseline_acoustic/requirements.txt

.venv/bin/python baseline_acoustic/extract_features.py --workers 4
.venv/bin/python baseline_acoustic/run_experiment.py --jobs 4
.venv/bin/python -m pytest -q baseline_acoustic/tests
```

Feature and ADR caches are reused when their settings match. Use `--force` on
feature extraction or `--force-adr` on the experiment only when regeneration
is intended.

## Method references

- Luz et al., *Detecting cognitive decline using speech only: The ADReSSo
  Challenge*, 2021, DOI `10.1101/2021.03.24.21254263` (also included locally as
  `diagnosis/Baseline_paper.pdf`).
- Haider et al., *An Assessment of Paralinguistic Acoustic Features for
  Detection of Alzheimer's Dementia in Spontaneous Speech*, IEEE JSTSP 14(2),
  2020. This is reference [12], which defines ADR.
- openSMILE Python documentation: <https://audeering.github.io/opensmile-python/>
