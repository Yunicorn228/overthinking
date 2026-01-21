#!/usr/bin/env python3
"""
Run Qwen2.5-7B-Instruct inference on ASDIV dataset.

Outputs JSONL in the format required by the overthinking evaluation pipeline:
{"problem": "...", "response": "...", "expected_answer": "..."}
"""

import argparse
import json
import os
from tqdm import tqdm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Run Qwen2.5-7B on ASDIV dataset")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name or path",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=500,
        help="Number of samples to process",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs/asdiv_qwen2.5_7b.jsonl",
        help="Output JSONL file path",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p sampling parameter",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


def load_asdiv_dataset(num_samples: int):
    """Load ASDIV dataset from HuggingFace."""
    print(f"Loading ASDIV dataset (first {num_samples} samples)...")
    
    # Try loading from HuggingFace
    try:
        # MU-NLPC/Calc-asdiv_a is a common source for ASDIV
        dataset = load_dataset("MU-NLPC/Calc-asdiv_a", split="test")
    except Exception:
        # Fallback to another source
        try:
            dataset = load_dataset("asdiv", split="test")
        except Exception:
            # Another fallback
            dataset = load_dataset("Nimbus0502/asdiv-math", split="train")
    
    # Limit to requested number of samples
    if len(dataset) > num_samples:
        dataset = dataset.select(range(num_samples))
    
    print(f"Loaded {len(dataset)} samples")
    return dataset


def format_problem(example: dict) -> tuple[str, str]:
    """
    Extract problem text and expected answer from dataset example.
    
    Returns:
        (problem_text, expected_answer)
    """
    # Handle different dataset formats
    if "body" in example and "question" in example:
        # Standard ASDIV format
        problem = f"{example['body']} {example['question']}"
    elif "problem" in example:
        problem = example["problem"]
    elif "question" in example:
        problem = example["question"]
    elif "input" in example:
        problem = example["input"]
    else:
        # Try to find any text field
        for key in ["text", "query", "prompt"]:
            if key in example:
                problem = example[key]
                break
        else:
            raise ValueError(f"Could not find problem field in example: {example.keys()}")
    
    # Extract answer
    if "answer" in example:
        answer = str(example["answer"])
    elif "solution" in example:
        answer = str(example["solution"])
    elif "target" in example:
        answer = str(example["target"])
    elif "output" in example:
        answer = str(example["output"])
    else:
        answer = ""
    
    return problem.strip(), answer.strip()


def build_prompt(problem: str) -> list[dict]:
    """Build chat messages for the model."""
    system_message = "You are a helpful assistant that solves math problems step by step. Show your reasoning process clearly before giving the final answer."
    
    user_message = f"""Solve the following math problem step by step. Think through each step carefully and show your work.

Problem: {problem}

Please solve this problem and provide your answer."""

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    return messages


def main():
    args = parse_args()
    
    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    
    # Ensure output directory exists
    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    dataset = load_asdiv_dataset(args.num_samples)
    
    # Load model and tokenizer
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Check for existing progress to support resuming
    completed_count = 0
    if os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as f:
            completed_count = sum(1 for _ in f)
        print(f"Found existing output with {completed_count} completed samples, resuming...")
    
    # Skip already completed samples
    if completed_count > 0:
        dataset = dataset.select(range(completed_count, len(dataset)))
    
    print(f"Running inference on {len(dataset)} samples...")
    print(f"Output will be saved to: {args.output_file}")
    
    # Open file in append mode to save results incrementally
    with open(args.output_file, "a", encoding="utf-8") as outfile:
        with torch.no_grad():
            for example in tqdm(dataset, desc="Generating responses"):
                try:
                    problem, expected_answer = format_problem(example)
                    
                    # Build prompt
                    messages = build_prompt(problem)
                    
                    # Apply chat template
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    
                    # Tokenize
                    inputs = tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=4096,
                    ).to(model.device)
                    
                    # Generate
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    
                    # Decode response (only the generated part)
                    response = tokenizer.decode(
                        outputs[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True,
                    )
                    
                    # Save result in required format
                    result = {
                        "problem": problem,
                        "response": response.strip(),
                        "expected_answer": expected_answer,
                    }
                    
                    # Write immediately to file
                    outfile.write(json.dumps(result, ensure_ascii=False) + "\n")
                    outfile.flush()  # Ensure it's written to disk
                    completed_count += 1
                    
                except Exception as e:
                    print(f"Error processing example: {e}")
                    continue
    
    print("Done!")
    print(f"Output saved to: {args.output_file}")
    print(f"Total samples processed: {completed_count}")


if __name__ == "__main__":
    main()

