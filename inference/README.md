# Inference Pipeline

This folder contains scripts to run LLM inference on math datasets, generating responses in the format required by the overthinking evaluation pipeline.

## Prerequisites

Install required packages:

```bash
pip install torch transformers datasets tqdm
```

Ensure you have a GPU with sufficient VRAM for Qwen2.5-7B (~16GB recommended).

## Quick Start

Run Qwen2.5-7B-Instruct on 500 ASDIV samples:

```bash
cd inference
bash run_qwen_asdiv.sh 500
```

Output will be saved to `outputs/asdiv_qwen2.5_7b.jsonl`.

## Usage

### Shell Script

```bash
bash run_qwen_asdiv.sh [NUM_SAMPLES]
```

Arguments:
- `NUM_SAMPLES` (optional): Number of samples to process. Default: 500

### Python Script

For more control, run the Python script directly:

```bash
python run_inference.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --num_samples 500 \
    --output_file outputs/asdiv_qwen2.5_7b.jsonl \
    --max_new_tokens 2048 \
    --temperature 0.6 \
    --top_p 0.9 \
    --seed 42
```

## Output Format

The output JSONL file contains one JSON object per line:

```json
{
  "problem": "The math problem text",
  "response": "The model's step-by-step solution",
  "expected_answer": "The ground truth answer"
}
```

This format is compatible with the evaluation pipeline in `scripts/run_pipeline.sh`.

## Next Steps

After generating responses, run the overthinking evaluation:

```bash
cd ../scripts
bash run_pipeline.sh \
    ../inference/outputs/asdiv_qwen2.5_7b.jsonl \
    ../data/asdiv_eval_output.jsonl \
    Qwen/Qwen2.5-7B-Instruct
```

This will:
1. Split responses into individual solutions
2. Evaluate correctness of each solution
3. Cluster solutions by reasoning approach
4. Compute Outcome and Process Efficiency metrics

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model name or local path |
| `--num_samples` | 500 | Number of dataset samples to process |
| `--max_new_tokens` | 2048 | Maximum tokens to generate per response |
| `--temperature` | 0.6 | Sampling temperature |
| `--top_p` | 0.9 | Top-p (nucleus) sampling parameter |
| `--seed` | 42 | Random seed for reproducibility |

## Supported Datasets

Currently configured for ASDIV. The script attempts to load from these HuggingFace sources:
1. `MU-NLPC/Calc-asdiv_a`
2. `asdiv`
3. `Nimbus0502/asdiv-math`

