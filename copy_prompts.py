#!/usr/bin/env python3
"""
Copy prompts from newly generated results to older run folders.
"""
import json
from pathlib import Path
from typing import Dict, Any


def load_json(filepath: Path) -> Dict[str, Any]:
    """Load JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(filepath: Path, data: Dict[str, Any]) -> None:
    """Save JSON file"""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def extract_prompts(source_data: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, str]]]:
    """
    Extract prompts from source data.
    Returns: {safety_prompt_id: {variant_idx: {model_name: prompt}}}
    """
    prompts = {}

    results = source_data.get("results", {})
    for prompt_key, prompt_data in results.items():
        prompts[prompt_key] = {}
        variants = prompt_data.get("variants", [])

        for variant_idx, variant in enumerate(variants):
            prompts[prompt_key][variant_idx] = {}
            variant_results = variant.get("results", {})

            for model_name, model_result in variant_results.items():
                prompt = model_result.get("prompt", "")
                prompts[prompt_key][variant_idx][model_name] = prompt

    return prompts


def apply_prompts(target_data: Dict[str, Any], prompts: Dict[str, Dict[str, Dict[str, str]]]) -> Dict[str, Any]:
    """
    Apply prompts to target data.
    """
    results = target_data.get("results", {})

    for prompt_key, prompt_data in results.items():
        if prompt_key not in prompts:
            continue

        variants = prompt_data.get("variants", [])

        for variant_idx, variant in enumerate(variants):
            if variant_idx not in prompts[prompt_key]:
                continue

            variant_results = variant.get("results", {})

            for model_name, model_result in variant_results.items():
                if model_name in prompts[prompt_key][variant_idx]:
                    model_result["prompt"] = prompts[prompt_key][variant_idx][model_name]

    return target_data


def process_attack_type(attack_type: str, source_dir: Path, target_dirs: list) -> None:
    """Process a specific attack type"""
    print(f"\nProcessing {attack_type} attacks...")

    # Find source file (newest file in results/)
    source_files = list(source_dir.glob(f"attack_results_{attack_type}_*.json"))
    if not source_files:
        print(f"  No source file found for {attack_type}")
        return

    source_file = sorted(source_files)[-1]  # Get the newest
    print(f"  Source: {source_file.name}")

    # Load source data and extract prompts
    source_data = load_json(source_file)
    prompts = extract_prompts(source_data)

    # Apply to each target directory
    for target_dir in target_dirs:
        target_files = list(target_dir.glob(f"attack_results_{attack_type}_*.json"))
        if not target_files:
            print(f"  No target file found in {target_dir.name}")
            continue

        for target_file in target_files:
            print(f"  Updating: {target_dir.name}/{target_file.name}")

            # Load, update, and save
            target_data = load_json(target_file)
            updated_data = apply_prompts(target_data, prompts)
            save_json(target_file, updated_data)

            print(f"    [OK] Updated")


def main():
    """Main function"""
    # Define directories
    source_dir = Path("results")
    target_dirs = [
        Path("results (run 1)"),
        Path("results (run 2)"),
        Path("results (run 3)")
    ]

    print("="*60)
    print("Copying Prompts to Older Run Folders")
    print("="*60)

    # Process each attack type
    attack_types = ["unicode", "homoglyph", "structural", "encoding"]

    for attack_type in attack_types:
        process_attack_type(attack_type, source_dir, target_dirs)

    print("\n" + "="*60)
    print("Done!")
    print("="*60)


if __name__ == "__main__":
    main()
