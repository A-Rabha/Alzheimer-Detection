#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Main entry point for feature extraction and dataset construction.

This script:
1. Reads preprocessed audio file paths
2. Associates them with labels
3. Extracts AM-FM spectrogram-based features
4. Iterates over multiple parameter configurations
5. Saves merged feature-label CSVs for downstream modeling

Author: Seema
"""

print(f"\n==== Entered code ====")

import os 
import numpy as np
import pandas as pd
import argparse
from pathlib import Path

#%% Load required libraries and files
from utils import *
from get_am_fm_spectrogram_feats import *	# Low frequency spectrogram functions
from rfa_single_conf import *

print(f"\n==== Libraries loaded ====")

#%% Parse command-line arguments
parser = argparse.ArgumentParser(description="AM-FM spectrogram feature extraction")
parser.add_argument("--specwindowsecs", type=int, default=5,
                    help="Spectrogram window length in seconds")
parser.add_argument("--specstrides", type=int, default=200,
                    help="Spectrogram stride length")

args = parser.parse_args()

print("specwindowsecs:", args.specwindowsecs)
print("specstrides:", args.specstrides)

# Assign CLI arguments to variables
specwindowsecs = args.specwindowsecs
specstrides = args.specstrides

# Parameter sweeps
dct_nums = [2, 3, 4, 5, 6] 
num_R_forms = [4, 5, 6, 7, 8]
 
#%% 
# Text file containing paths to processed (combined) audio files
repo_root = Path(__file__).resolve().parents[1]
workspace_root = Path(__file__).resolve().parents[2]
processed_files_txt = repo_root / "data" / "processed" / "train" / "processed_files.txt"
# CSV containing labels for each sample
labels_file_csv = workspace_root / "diagnosis" / "train" / "adresso-train-mmse-scores.csv"
# Output directory for merged feature CSVs
merged_csv = repo_root / "data" / (
    "train_csv_specstrides_{}_specwindowsecs_{}".format(specstrides, specwindowsecs)
)
# Create output directory if it does not exist
merged_csv.mkdir(parents=True, exist_ok=True)
print(f"Folder '{merged_csv}' is ready")

print(f"\n==== Declaration done ====")

#%% 
# Read text file to obtain sample name and file path
processed_files = []
if os.path.exists(processed_files_txt):
    with open(processed_files_txt, "r") as f:
        processed_files = [line.strip() for line in f.readlines()]

# Extract sample names by removing suffixes
# Assumes filenames follow: <sample>_combined.wav
processed_files_clean = [os.path.basename(f).replace("_combined", "").replace(".wav", "") for f in processed_files]

# Create DataFrame linking sample names to audio paths
df_processed = pd.DataFrame({"file_name": processed_files_clean, "processed_path": processed_files})

#%% 
# Read labels CSV
df_labels = pd.read_csv(labels_file_csv)
print(f"\n==== File names and labels processed ====")
#%%
# Reuse each recording's AM/FM spectrograms across all feature configurations.
merged_rows = {
    (dct_num, num_R_form): []
    for dct_num in dct_nums
    for num_R_form in num_R_forms
}

for _, row in df_processed.iterrows():
    sample_name = row["file_name"]
    wav_path = row["processed_path"]
    print(f"Extracting spectrograms for {sample_name}")

    fm_spec_mag, fm_spec_fre = get_FM_spectrogram(
        wav_path, specwindowsecs, specstrides
    )
    am_spec_mag, am_spec_fre = get_AM_spectrogram(
        wav_path, specwindowsecs, specstrides
    )

    for dct_num in dct_nums:
        for num_R_form in num_R_forms:
            features = extract_features_spectrogram_from_specs(
                am_spec_mag,
                am_spec_fre,
                fm_spec_mag,
                fm_spec_fre,
                dct_num,
                num_R_form,
            )
            meta = pd.Series({"sample_name": sample_name, "wav_path": wav_path})
            processed_data = pd.concat([meta, features])
            df_row = pd.DataFrame([processed_data])
            df_merged = pd.merge(
                df_labels,
                df_row,
                left_on="adressfname",
                right_on="sample_name",
                how="inner",
            )
            merged_rows[(dct_num, num_R_form)].append(df_merged)

for dct_num in dct_nums:
    for num_R_form in num_R_forms:
        output_file_path = merged_csv / (
            f"dct_num_{dct_num}_num_R_form_{num_R_form}_combined.csv"
        )
        pd.concat(
            merged_rows[(dct_num, num_R_form)], ignore_index=True
        ).to_csv(output_file_path, index=False)
        print(f"Merged file saved to: {output_file_path}")
