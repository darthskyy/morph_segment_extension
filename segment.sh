#!/bin/bash
set -e

# Resolve script directory to allow running from anywhere
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
cd "$SCRIPT_DIR"

source ~/.ml-venv/bin/activate
languages=("nbl" "nso" "ssw" "sot" "tsn" "tso" "ven" "xho" "zul")

echo "Starting segmentation pipeline..."

for lang in "${languages[@]}"; do
    input_file=".words/$lang.txt"
    filtered_file=".words_filtered/$lang.txt"
    output_file=".words_seg_gen/$lang.txt"
    model_path=".segmenters/segmenter_$lang.pkl"

    echo "======================================="
    echo "Processing language: $lang"
    
    if [ ! -f "$input_file" ]; then
        echo "Warning: Input file $input_file does not exist. Skipping $lang."
        continue
    fi

    # 1. Filter out disallowed words
    echo "-> Filtering words..."
    python3 filter.py "$input_file" "$filtered_file"
    
    # 2. Separate concatenated words (in-place on filtered file)
    echo "-> Separating words..."
    python3 separate.py "$filtered_file" "$filtered_file"
    
    # 3. Infer morphological segmentation
    echo "-> Running morphological segmenter..."
    python3 morph_segmenter.py --mode infer \
        --model_path "$model_path" \
        --input_path "$filtered_file" \
        --output_path "$output_file"

    echo "Completed processing for language: $lang"
    echo "======================================="
done

echo "Segmentation pipeline finished successfully."