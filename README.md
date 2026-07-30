# Morphological Segmenter Tool

This directory contains a suite of tools for training and inferring Conditional Random Field (CRF) models used for morphological segmentation of South African languages. It uses the `sklearn-crfsuite` to parse and align characters to their morphological representations.

## Requirements

You must install the project dependencies to run these scripts:
```bash
pip install -r requirements.txt
```

You will also need an active HuggingFace token if you are downloading training datasets. Place this in a `.env` file at the root or within this directory:
```
HF_TOKEN=your_token_here
CACHE_DIR=.cache
```

## Tools Overview

### 1. `morph_segmenter.py`
The main Python script handling the training and inference of CRF segmenters. It leverages `SimpleCRFSegmenter` class which implements Levenshtein-based alignment of surface forms to canonical morphemes and extracts n-gram features for training.

**Training a model:**
To train the model on a specific language (e.g., `nbl`):
```bash
python morph_segmenter.py --mode train --languages nbl --save_dir .segmenters
```
*Note: If no languages are specified, the script trains all default languages (`afr`, `nbl`, `ssw`, `xho`, `zul`, `nso`, `sot`, `tsn`, `ven`, `tso`).*

**Running Inference:**
To run segmentation inference on a list of words using a pre-trained model:
```bash
python morph_segmenter.py --mode infer --model_path .segmenters/segmenter_nbl.pkl --input_path input_words.txt --output_path segmented_output.txt
```
*Optional parameters: You can use `--with_scores` to output CRF confidence scores for the segmentation.*

### 2. `filter.py`
A simple data cleaning script to remove unwanted lines containing certain substrings (like country names, etc..; they are not useful for morphological segmentation).
**Usage:**
```bash
python filter.py <input_file> <output_file>
```

### 3. `separate.py`
A data pre-processing script to resolve instances of words mistakenly concatenated via newlines by splitting words like `wordNWord` into `word` and `Word`.
**Usage:**
```bash
python separate.py <input_file> <output_file>
```

### 4. `segment.sh`
A bash wrapper script that automates the end-to-end pipeline:
1. Filters out unwanted words using `filter.py`.
2. Cleans up concatenation issues using `separate.py`.
3. Runs inference via `morph_segmenter.py` for multiple languages.

**Usage:**
Update the language array or paths inside `segment.sh` if necessary, then run:
```bash
./segment.sh
```

## Directory Structure
- `.segmenters/`: Recommended default directory where trained `.pkl` models are stored.
- `.words_filtered/`: Typical intermediate directory for cleaned texts (used by `segment.sh`).
- `.words_seg_gen/`: Typical final output directory for segmentation results.
