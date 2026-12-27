## Setup

Run these commands from the `SpeechProject` directory:

```bash
conda env create -f environment.yml
conda activate rfa_env
```

The existing dataset must remain in the sibling `diagnosis` directory. The
scripts resolve this location automatically; do not copy the dataset into
`SpeechProject`.

```text
workspace\
├── diagnosis\
└── SpeechProject\
```

The scripts expect training audio and segmentations under
`diagnosis\train\audio` and `diagnosis\train\segmentation`, and test files
under `diagnosis\test-dist\audio` and `diagnosis\test-dist\segmentation`.
Three labeled training recordings (`adrso024`, `adrso056`, and `adrso078`)
have no matching WAV files in the provided dataset and will not produce
features.

## Run the AM/FM workflow

Run from the `SpeechProject` directory, in this order:

The feature scripts sweep 25 parameter combinations. Each classification and
regression training script then sweeps 75 feature/model configurations with
150 Optuna trials, so full runs can take a long time.

The AM/FM spectrograms are computed once per recording and reused across the
25 settings; the feature formulas are unchanged. If an FM spectrogram has no
nonzero rows, its DCT features are zero and its variance features use the
existing `-1000` missing-feature sentinel.

```powershell
python features\pre_processing_audio_files_train.py
python features\list_audio_files_train.py
python features\main.py
python features\splitting_dataset_train.py

python features\pre_processing_audio_files_test.py
python features\list_audio_files_test.py
python features\main_test.py
python features\splitting_dataset_test.py

python models\classification\ml_models\clasification_training.py
python models\regression\regression_training.py
```

---

## Workflow

### 1. Pre-process audio files (`pre_processing_audio_files_train.py` and `pre_processing_audio_files_test.py`)

**Purpose**: Extracts and concatenates segments spoken by the participant ("PAR") from raw audio files.

* **Input**: 
  * Directory containing `.wav` audio files.
  * Corresponding segmentation `.csv` files

* **Output**: Processed audio files named `<sample>_combined.wav`


### 2. Generate list of usable audio files (`list_audio_files_train.py` and `list_audio_files_test.py`)

**Purpose**: Creates a text file containing paths to all processed audio files to be used for feature extraction.

* **Input**: Directory containing processed `_combined.wav` files
* **Output**: `processed_files.txt` containing one audio file path per line


### 3. Extract features (`main.py` and `main_test.py`)

**Purpose**: Extracts AM–FM spectrogram-based features from processed audio files and merges them with labels.
* **Inputs**:

  * `.txt` file containing paths to processed `.wav` files
  * `.csv` file containing labels
  * Output directory for saving extracted features

* **Command-line arguments**:

  * --specwindowsecs: Spectrogram window length in seconds
  * --specstrides: Spectrogram stride length

* **Output**: `.csv` files containing extracted features for different parameter configurations
(varying dct_num and num_R_form)


### 4. Split the features (`splitting_dataset_train.py` and `splitting_dataset_test.py`)

* **Purpose**: Splits the extracted feature datasets into:
  * Variance-based AM/FM features
  * DCT-based AM/FM features
  * Combined variance + DCT features

* **Inputs**:
  `.csv` files containing extracted features

* **Output**: Separate `.csv` files for:
  * Variance features
  * DCT features
  * Combined features

---

