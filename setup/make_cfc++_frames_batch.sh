#!/bin/bash
# Build the CFC22 input frames (make_cfc++_frames.py) for every clip of the three Kenai domains:
# ${CFC22_ROOT}/frames/raw/<domain>/<clip>/ -> ${CFC22_ROOT}/frames/cfc++/<domain>/<clip>/
#   bash setup/make_cfc++_frames_batch.sh
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"   # site paths, set in paths.sh at the repository root
set -e  # stop at the first clip that fails

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
domains=("kenai-train" "kenai-val" "kenai-channel")
for domain in "${domains[@]}"; do
    INPUT_ROOT="${CFC22_ROOT}/frames/raw/$domain"
    OUTPUT_ROOT="${CFC22_ROOT}/frames/cfc++/$domain"
    SCRIPT_PATH="${SETUP_DIR}/make_cfc++_frames.py"
    mkdir -p "$OUTPUT_ROOT"

    # one subdirectory per clip
    total=$(find "$INPUT_ROOT" -mindepth 1 -maxdepth 1 -type d | wc -l)
    count=0

    echo "Found $total subdirectories in $INPUT_ROOT"
    echo "Output will be saved to $OUTPUT_ROOT"
    echo "============================================"

    for input_dir in "$INPUT_ROOT"/*/; do
        clip_name=$(basename "$input_dir")
        output_dir="$OUTPUT_ROOT/$clip_name"
        
        count=$((count + 1))
        echo ""
        echo "[$count/$total] Processing: $clip_name"
        echo "  Input:  $input_dir"
        echo "  Output: $output_dir"
        
        python "$SCRIPT_PATH" \
            --input-dir "$input_dir" \
            --output-dir "$output_dir"
        
        echo "  ✓ Success"
    done

    echo ""
    echo "============================================"
    echo "Finished processing $count subdirectories"
done
