#!/bin/bash

set -u

# Directories
SCRIPT_DIR="07_biomarkers"
PYTHON_SCRIPT="$SCRIPT_DIR/random_controls.py"
CALLABLE_BED="$SCRIPT_DIR/callable_wgbs.bed"

# Process each biomarker CSV in the current directory
for input_file in *_biomarkers.csv; do

    [[ "$input_file" == *_random_biomarkers.csv ]] && continue

    # Skip if no matching files exist
    [ -f "$input_file" ] || continue

    # Generate output filename
    output_file="${input_file%_biomarkers.csv}_random_biomarkers.csv"

    echo "=========================================="
    echo "Input:  $input_file"
    echo "Output: $output_file"
    echo "=========================================="

    python3 "$PYTHON_SCRIPT" \
        "$input_file" \
        "$CALLABLE_BED" \
        -o "$output_file"

    if [ $? -eq 0 ]; then
        echo "SUCCESS: $output_file"
    else
        echo "ERROR: Failed to process $input_file"
    fi

done

echo "All biomarker files processed."

