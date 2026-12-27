ADReSSo 2021 DIAGNOSIS DATASET AND BASELINE PAPER NOTES
======================================================

Scope
-----
This project will use only the ADReSSo diagnosis data for:

1. Task 1: binary Alzheimer's dementia (AD) versus cognitively normal
   control (CN) classification.
2. Task 2: Mini-Mental State Examination (MMSE) score estimation as a
   regression problem.

The baseline paper also describes Task 3, prediction of cognitive decline
over two years from a different verbal-fluency dataset. Task 3 is outside the
scope of this project and its data are not present in this directory.


What the diagnosis data contain
-------------------------------
Each instance is a recording of a participant describing the Cookie Theft
picture from the Boston Diagnostic Aphasia Examination. A recording can also
contain an investigator giving instructions or interacting with the
participant. The challenge provides speech audio, not manual transcripts.
Automatic speech recognition (ASR) may be used to derive transcripts.

According to the paper, the recordings were enhanced by stationary-noise
removal and volume-normalised. The diagnosis dataset was propensity-score
matched on age and gender to reduce those confounds, and its train/test split
was constructed to preserve that balance. There should be one recording per
participant, avoiding subject overlap across splits. Age and gender metadata
are not included in this checkout, so the matching cannot be independently
reconstructed here.

The paper describes 237 diagnosis recordings, split approximately 70/30:

  Intended training subjects: 166
  Test subjects:              71
  Intended total:            237


Directory structure
-------------------
.
|-- readme_dataset.txt                         <- this document
`-- diagnosis/
    |-- Baseline_paper.pdf                     <- ADReSSo baseline paper
    |-- README.md                              <- original train-data notes
    |-- train/
    |   |-- adresso-train-mmse-scores.csv      <- train IDs, MMSE, diagnosis
    |   |-- audio/
    |   |   |-- ad/*.wav                       <- AD-labelled recordings
    |   |   `-- cn/*.wav                       <- control recordings
    |   `-- segmentation/
    |       |-- ad/*.csv                       <- AD diarisation intervals
    |       `-- cn/*.csv                       <- control diarisation intervals
    `-- test-dist/
        |-- README                             <- original submission notes
        |-- audio/*.wav                        <- test recordings; no class dirs
        |-- segmentation/*.csv                 <- test diarisation intervals
        `-- test_set_labels/
            |-- test_results_task1_groundtruth_classification_ad_vs_cn.csv
            `-- test_results_task2_groundtruth_mmse_score_estimation_regression.csv


Current-checkout inventory and integrity audit
----------------------------------------------
These counts describe this local copy, not merely the paper:

                                      AD       CN       Total
  Training label rows                 87       79         166
  Training segmentation CSVs          87       79         166
  Training WAV files                  84       79         163

  Test classification labels          35       36          71
  Test MMSE labels                      -        -          71
  Test segmentation CSVs                -        -          71
  Test WAV files                        -        -          71

Test labels use "ProbableAD" (35) and "Control" (36), rather than the
lower-case train labels "ad" and "cn".

Important: three AD training WAV files are missing from this checkout:

  adrso024.wav
  adrso056.wav
  adrso078.wav

All three IDs have a row in adresso-train-mmse-scores.csv and a segmentation
CSV, but no audio file. Therefore an audio-only experiment currently has 163
usable training instances (84 AD and 79 CN), not 166. Do not silently create
empty inputs for these subjects. Either recover the missing WAVs or explicitly
exclude these three IDs and report the resulting sample size. This also means
the paper's exact 166-subject cross-validation results cannot be reproduced
from this checkout as it stands.

All 71 test IDs have a WAV, segmentation CSV, classification label, and MMSE
label. The entire diagnosis directory is about 2.0 GB in this checkout.


Identifiers and label files
---------------------------
Training IDs look like "adrso025". Test IDs look like "adrsdt1". The numeric
parts are not contiguous, and lexical ordering is not numeric ordering. Always
join tables and files by the complete subject ID; never align records only by
row number or list position.

diagnosis/train/adresso-train-mmse-scores.csv

  Column 1: unnamed legacy row/index column; do not use as the subject ID.
  adressfname: canonical training subject/file stem, for example adrso025.
  mmse: integer MMSE target.
  dx: lower-case diagnosis label, either ad or cn.

For a training ID X, the expected paths are:

  diagnosis/train/audio/<dx>/X.wav
  diagnosis/train/segmentation/<dx>/X.csv

diagnosis/test-dist/test_set_labels/
test_results_task1_groundtruth_classification_ad_vs_cn.csv

  ID: canonical test file stem.
  Dx: ProbableAD or Control.

diagnosis/test-dist/test_set_labels/
test_results_task2_groundtruth_mmse_score_estimation_regression.csv

  ID: canonical test file stem.
  MMSE: integer MMSE target.

For test ID X, the paths are:

  diagnosis/test-dist/audio/X.wav
  diagnosis/test-dist/segmentation/X.csv

The two test ground-truth files are available locally because this is a
post-challenge dataset copy. They should be kept locked away from feature
selection, preprocessing choices, hyperparameter tuning, threshold selection,
and model selection. Use them only for the final evaluation.


Target definitions
------------------
Task 1 - AD versus CN classification

  Canonical internal mapping:
    cn / Control       -> 0
    ad / ProbableAD    -> 1

  Input allowed by the challenge: information derived from speech, either
  acoustic features from the signal or linguistic features from ASR output.
  Output: one binary prediction per subject.
  Primary metric in the baseline paper: classification accuracy.

  Also report a confusion matrix, per-class precision/recall/F1, macro-F1,
  sensitivity, and specificity for a more informative medical-ML evaluation.
  These extra metrics must not be confused with the paper's official accuracy
  comparison.

Task 2 - MMSE score estimation

  Input: speech-derived information for the same picture-description session.
  Output: one numeric MMSE prediction per subject.
  Primary metric in the baseline paper: root mean squared error (RMSE):

    RMSE = sqrt(mean((predicted_MMSE - true_MMSE)^2))

  Lower RMSE is better. MAE and Pearson correlation may be reported as
  secondary metrics. MMSE conventionally lies from 0 to 30; the observed local
  values span 3-30 in training and 5-30 in test. If predictions are clipped to
  [0, 30], declare that choice before test evaluation.

Do not feed a subject's true MMSE value into the AD classifier or its true
diagnosis into the MMSE regressor. Although the targets are correlated, doing
so violates the speech-only task and leaks clinical ground truth. A shared
audio encoder with two prediction heads is a valid multitask design as long as
only speech-derived inputs are used.


Observed label summary
----------------------
Training label table (166 rows):

  Group   N    MMSE min   MMSE max   MMSE mean   MMSE sample SD
  AD      87       3          28        17.437          5.328
  CN      79      26          30        28.987          1.149

Test ground truth (71 rows):

  Group          N    MMSE min   MMSE max   MMSE mean   MMSE sample SD
  ProbableAD    35       5          30        18.857          5.801
  Control       36      24          30        28.861          1.268
  All           71       5          30        23.930          6.521

The strong association between diagnosis and MMSE is real in this dataset and
can encourage shortcuts. Evaluate both targets independently and inspect errors
within each diagnostic group rather than assuming that one target substitutes
for the other.


Audio format
------------
The local WAV files all use a 44.1 kHz sample rate, but channel count and sample
encoding are heterogeneous. A loader must not assume mono 16-bit PCM.

Training AD WAVs (84 present):

  62 mono,   16-bit signed-integer PCM
   8 stereo, 16-bit signed-integer PCM
  14 stereo, 32-bit floating-point PCM
  Duration: 35.26-224.56 s; mean 83.12 s; total 116.36 min

Training CN WAVs (79):

  64 mono,   16-bit signed-integer PCM
  14 stereo, 16-bit signed-integer PCM
   1 mono,   32-bit floating-point PCM
  Duration: 22.79-168.61 s; mean 68.76 s; total 90.54 min

Test WAVs (71):

  63 mono,   16-bit signed-integer PCM
   8 stereo, 16-bit signed-integer PCM
  Duration: 22.35-150.15 s; mean 72.79 s; total 86.14 min

Choose and document a consistent preprocessing policy, for example downmixing
to mono, resampling to the model's required rate, and converting samples to a
common floating-point scale. Apply the identical policy to train, validation,
and test audio. Because duration differs between groups, duration can become a
shortcut feature; measure its influence and avoid accidental padding/masking
leakage.


Segmentation/diarisation CSVs
-----------------------------
Every segmentation file has these columns:

  Column 1: unnamed row/index column.
  speaker: PAR for participant or INV for investigator.
  begin: segment start time in milliseconds.
  end: segment end time in milliseconds.

Intervals may touch or overlap. Code that extracts segments should validate
bounds, define how overlaps are handled, concatenate in time order, and avoid
counting overlapping audio twice unintentionally.

The full recordings include investigator speech. Two sensible, separately
reported experimental conditions are:

  1. Full recording: use the complete WAV. This is closest to the paper's
     acoustic baseline, which did not use segmentation/diarisation.
  2. Participant-only: keep PAR intervals and remove INV speech.

Do not mix these conditions in a single result without clearly documenting the
procedure. Segmentation contains speaker/timing information but no transcript.


What the baseline paper did
---------------------------
Paper:

  Saturnino Luz, Fasih Haider, Sofia de la Fuente, Davida Fromm, and
  Brian MacWhinney, "Detecting cognitive decline using speech only:
  The ADReSSo Challenge," 2021.
  DOI: 10.1101/2021.03.24.21254263

The included PDF is a five-page medRxiv preprint posted on 27 March 2021 and
marked as not peer reviewed at that time. It is the challenge/data and baseline
paper, not a claim of current state-of-the-art performance.

Acoustic representation:

  - Non-overlapping 100 ms windows.
  - 88 eGeMAPS low-level descriptors/functionals per frame.
  - Active Data Representation (ADR), using self-organising-map clustering and
    second-order features, to obtain a recording-level representation.
  - No speech segmentation or diarisation was given to this acoustic pipeline.

Linguistic representation:

  - Google Cloud Speech Recogniser generated automatic transcripts.
  - Transcripts were converted to CHAT format.
  - CLAN MOR supplied lexical and morphological descriptions.
  - CLAN EVAL produced 34 measures; FREQ was used for moving-average
    type-token ratio (MATTR).

Task 1 models included LDA, decision tree (DT), linear SVM, a 50-tree Tree
Bagger (TB), and k-nearest neighbours (KNN). The DT/TB leaf size and KNN k were
searched from 1 to 20; the linear SVM box constraint was searched from 0.1 to
1.0. Validation used leave-one-subject-out cross-validation.

Selected Task 1 accuracy results from Table 1:

                         LDA     DT      SVM     TB      KNN
  CV acoustic           62.65   78.92   69.28   65.06   65.06
  CV linguistic         72.29   72.89   72.89   75.90   65.06
  Test acoustic         50.70   60.56   64.79   63.38   53.52
  Test linguistic       76.06   74.65   77.46   73.24   59.15

Late decision fusion of the best acoustic and linguistic predictions achieved
78.87% test accuracy (56 of 71 correct). The lower test performance of some
models relative to cross-validation was discussed as probable overfitting.

Task 2 models included linear regression (LR), DT/CART, radial-basis-function
support vector regression (SVR), random-forest regression (RF), and Gaussian
process regression (GP). The paper specifies DT leaf size 20, SVR box
constraint 0.1, and a squared-exponential GP kernel.

Selected Task 2 RMSE results from Table 2:

                         LR      DT      SVR     RF      GP
  CV acoustic            6.88    6.88    6.96    7.89    6.71
  CV linguistic          6.65    5.92    6.42    7.02    6.50
  Test acoustic          6.23    6.47    6.09    8.18    6.81
  Test linguistic        5.87    6.24    5.28    6.94    5.43

The best single test result was linguistic SVR at RMSE 5.28. Weighted late
fusion gave test RMSE 5.29 with Pearson r = 0.69, so fusion did not improve on
the best linguistic model at test time.

The central lesson of the baseline is that automatically derived linguistic
features remained useful despite ASR errors, acoustic and linguistic features
were complementary for AD classification, and cross-validation performance
did not always predict test performance. The supplied segmentation enables an
additional participant-only condition, but it was not used by the paper's
acoustic baseline.


Recommended experimental protocol for this project
---------------------------------------------------
1. Build one manifest keyed by subject ID. Validate that every selected row has
   its required audio, labels, and optional segmentation before training.
2. Exclude or recover adrso024, adrso056, and adrso078 before defining folds.
   Record the decision and exact resulting sample count.
3. Keep the 71 test cases untouched until the final evaluation. Develop only
   on the training set, using subject-level folds. Leave-one-subject-out CV
   matches the baseline; repeated stratified group CV can be an additional
   robustness analysis.
4. Fit every learned preprocessing step only on the current training fold.
   This includes normalisation, feature selection, vocabulary construction,
   imputers, PCA, ASR/text feature choices informed by labels, and calibration.
5. Use the same folds when comparing acoustic, ASR/linguistic, fused, and
   multitask systems. Aggregate predictions per subject before scoring.
6. Report full-recording and PAR-only experiments separately. Document channel
   conversion, resampling, segmentation, padding/truncation, augmentation, and
   random seeds.
7. For Task 1, select models without looking at test accuracy and report at
   least accuracy plus the confusion matrix and class-wise metrics.
8. For Task 2, select models by validation RMSE and report RMSE, MAE, and
   correlation. Also inspect errors separately for AD and CN because the CN
   scores occupy a narrow, high-MMSE range.
9. Compare to the paper only when the input condition, metric, split, and
   available subject count are clearly stated. The missing training audio means
   an exact baseline reproduction is not currently possible.


Common pitfalls
---------------
- Treating the unnamed CSV index as the subject ID.
- Depending on directory or CSV row order instead of joining by full ID.
- Assuming every labelled training subject has a WAV.
- Assuming all WAVs are mono 16-bit PCM.
- Letting the supplied test ground truth influence development decisions.
- Using true MMSE as an AD-classification feature, or diagnosis as an MMSE
  feature, despite the speech-only task definition.
- Leaving investigator speech in one split but removing it in another.
- Double-counting overlapping diarisation intervals.
- Mixing segment-level samples from one subject across train and validation.
- Reporting segment-level scores when the challenge target is subject-level.
- Comparing RMSE and accuracy numbers obtained on different subsets as if they
  were directly comparable to the published 166/71-subject baseline.


In short
--------
For this work, one subject/session produces two targets: an AD/CN class and an
MMSE score. Use audio or features/transcripts derived from audio, join all data
by subject ID, keep evaluation subject-level, and isolate the test labels. The
local copy supports 163 complete audio-labelled training cases and 71 complete
test cases until the three missing AD training WAVs are restored.


Implemented acoustic baseline
-----------------------------
The executable eGeMAPS + Active Data Representation (ADR) baseline is under:

  baseline_acoustic/

Its README.md documents the implementation, commands, selected training-only
LOSO configurations, final test results, comparison with the paper, and the
limits on exact reproduction caused by missing audio and unreported baseline
settings.
