#!/bin/bash
#
# Run Qwen2.5-7B-Instruct on ASDIV dataset
#
# Usage:
#   bash run_qwen_asdiv.sh [NUM_SAMPLES]
#
# Example:
#   bash run_qwen_asdiv.sh 500
#

set -e

# Configuration
MODEL="Qwen/Qwen2.5-7B-Instruct"
NUM_SAMPLES=500
MAX_NEW_TOKENS=2048
TEMPERATURE=0.6
TOP_P=0.9
SEED=42
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"  # Default to GPU 0, or use existing env var

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/outputs"
OUTPUT_FILE="${OUTPUT_DIR}/asdiv_qwen2.5_7b.jsonl"

# Create output directory if it doesn't exist
mkdir -p "${OUTPUT_DIR}"

echo "=============================================="
echo "Running Qwen2.5-7B on ASDIV Dataset"
echo "=============================================="
echo "Model:          ${MODEL}"
echo "Num Samples:    ${NUM_SAMPLES}"
echo "Max New Tokens: ${MAX_NEW_TOKENS}"
echo "Temperature:    ${TEMPERATURE}"
echo "Top-p:          ${TOP_P}"
echo "CUDA Devices:   ${CUDA_DEVICES}"
echo "Output File:    ${OUTPUT_FILE}"
echo "=============================================="

# Run inference
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
python "${SCRIPT_DIR}/run_inference.py" \
    --model "${MODEL}" \
    --num_samples "${NUM_SAMPLES}" \
    --output_file "${OUTPUT_FILE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --seed "${SEED}"

echo ""
echo "=============================================="
echo "Inference complete!"
echo "Output saved to: ${OUTPUT_FILE}"
echo "=============================================="
echo ""
echo "Next step: Run evaluation pipeline"
echo "  cd ../scripts"
echo "  bash run_pipeline.sh ../inference/outputs/asdiv_qwen2.5_7b.jsonl ../data/asdiv_eval_output.jsonl ${MODEL}"
echo ""

