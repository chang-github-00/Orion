#!/usr/bin/env python3

import datasets
import random
import re

def analyze_and_curate_microvqa():
    """Curate a subset of 50 MicroVQA perception problems following labbench format."""
    
    dataset = datasets.load_dataset("jmhb/microvqa", split="test")
    
    # Get all perception examples with their indices
    perception_examples = []
    for idx, example in enumerate(dataset):
        if example["task_str"] == "perception":
            perception_examples.append((idx, example))
    
    print(f"Found {len(perception_examples)} perception examples")
    
    # Keywords to prioritize (case-insensitive) - focusing on microscopy techniques AND patient/pathology data
    priority_keywords = [
        "confocal microscopy", "confocal", 
        "live cell imaging", "live cell", "live-cell",
        "fluorescence microscopy", "fluorescence", 
        "microscopy", "microscope", "microscopic",
        "immunofluorescence", "immunostaining",
        "time-lapse", "timelapse",
        "cell culture", "cultured cells", "cell line",
        "transfection", "transfected",
        "protein localization", "subcellular localization",
        "patient", "patients", "clinical", "biopsy", "biopsies", 
        "pathology", "pathological", "tissue sample", "tissue",
        "cancer", "tumor", "malignant", "benign", "diagnosis",
        "histopathology", "histological", "medical", "disease"
    ]
    
    # Keywords to avoid - only cryo-ET
    avoid_keywords = [
        "cryo-et", "cryo-electron tomography", "cryoet",
    ]
    
    def score_example(example):
        """Score an example based on keyword presence."""
        # Combine all text fields for analysis
        text_fields = [
            str(example.get("question", "")),
            str(example.get("key_question", "")),
            str(example.get("image_caption", "")),
            str(example.get("question_1", "") or ""),
            str(example.get("question_2", "") or ""),
            str(example.get("question_3", "") or ""),
            str(example.get("context_motivation", "") or "")
        ]
        
        full_text = " ".join(text_fields).lower()
        
        # Check for avoid keywords first
        for avoid_kw in avoid_keywords:
            if avoid_kw in full_text:
                return -100, ["AVOIDED: " + avoid_kw]  # Heavily penalize
        
        # Score based on priority keywords
        score = 0
        found_keywords = []
        
        for keyword in priority_keywords:
            if keyword in full_text:
                if keyword in ["confocal microscopy", "confocal"]:
                    score += 10
                    found_keywords.append(keyword)
                elif keyword in ["live cell imaging", "live cell", "live-cell"]:
                    score += 8
                    found_keywords.append(keyword)
                elif keyword in ["patient", "patients", "clinical", "biopsy", "biopsies"]:
                    score += 3
                    found_keywords.append(keyword)
                elif keyword in ["pathology", "pathological", "histopathology", "histological"]:
                    score += 3
                    found_keywords.append(keyword)
                elif keyword in ["cancer", "tumor", "malignant", "benign", "disease"]:
                    score += 2
                    found_keywords.append(keyword)
                elif keyword in ["fluorescence microscopy", "fluorescence", "immunofluorescence"]:
                    score += 6
                    found_keywords.append(keyword)
                elif keyword in ["tissue sample", "tissue", "medical", "diagnosis"]:
                    score += 5
                    found_keywords.append(keyword)
                elif keyword in ["microscopy", "microscope", "microscopic"]:
                    score += 4
                    found_keywords.append(keyword)
                elif keyword in ["transfection", "transfected", "cell culture", "cultured cells", "cell line"]:
                    score += 3
                    found_keywords.append(keyword)
                elif keyword in ["protein localization", "subcellular localization", "immunostaining"]:
                    score += 3
                    found_keywords.append(keyword)
                elif keyword in ["time-lapse", "timelapse"]:
                    score += 2
                    found_keywords.append(keyword)
        
        return score, found_keywords
    
    # Score all examples
    scored_examples = []
    for original_idx, example in perception_examples:
        score, keywords = score_example(example)
        scored_examples.append({
            "original_idx": original_idx,
            "score": score,
            "keywords": keywords,
            "example": example
        })
    
    # Sort by score (descending)
    scored_examples.sort(key=lambda x: x["score"], reverse=True)
    
    # Print analysis
    print("\nTop 10 scoring examples:")
    for i, item in enumerate(scored_examples[:10]):
        print(f"{i+1}. Index {item['original_idx']}: Score {item['score']}, Keywords: {item['keywords']}")
        print(f"   Question: {item['example']['question'][:100]}...")
    
    print(f"\nBottom 10 scoring examples:")
    for i, item in enumerate(scored_examples[-10:]):
        print(f"{i+1}. Index {item['original_idx']}: Score {item['score']}, Keywords: {item['keywords']}")
        print(f"   Question: {item['example']['question'][:50]}...")
    
    # Select top 50, but ensure we have variety and unique key_images
    selected_indices = []
    used_key_images = set()
    
    # First, take all high-scoring examples (score > 0) with unique key_images
    high_scoring = [item for item in scored_examples if item["score"] > 0]
    print(f"\nFound {len(high_scoring)} high-scoring examples")
    
    # Select from high-scoring examples ensuring unique key_images
    for item in high_scoring:
        if len(selected_indices) >= 50:
            break
        key_image = item["example"].get("key_image", "")
        if key_image not in used_key_images:
            selected_indices.append(item["original_idx"])
            used_key_images.add(key_image)
    
    # If we still need more examples, fill from remaining with unique key_images
    if len(selected_indices) < 50:
        remaining_examples = [item for item in scored_examples if item["score"] >= 0 and item["original_idx"] not in selected_indices]
        
        for item in remaining_examples:
            if len(selected_indices) >= 50:
                break
            key_image = item["example"].get("key_image", "")
            if key_image not in used_key_images:
                selected_indices.append(item["original_idx"])
                used_key_images.add(key_image)
    
    # Final fallback if still not enough (this should be rare)
    if len(selected_indices) < 50:
        remaining_examples = [item for item in scored_examples if item["original_idx"] not in selected_indices and item["score"] > -100]
        for item in remaining_examples:
            if len(selected_indices) >= 50:
                break
            selected_indices.append(item["original_idx"])
    
    # Ensure we have exactly 50
    selected_indices = selected_indices[:50]
    
    print(f"\nSelected {len(selected_indices)} examples")
    
    # Verify key_image uniqueness
    selected_key_images = []
    for original_idx in selected_indices:
        example = dataset[original_idx]
        key_image = example.get("key_image", "")
        selected_key_images.append(key_image)
    
    # Check for duplicates
    unique_key_images = set(selected_key_images)
    duplicates = len(selected_key_images) - len(unique_key_images)
    
    print(f"\nKey Image Verification:")
    print(f"- Total selected examples: {len(selected_indices)}")
    print(f"- Unique key_images: {len(unique_key_images)}")
    print(f"- Duplicates found: {duplicates}")
    
    if duplicates > 0:
        print("WARNING: Some examples share the same key_image!")
        # Find and report duplicates
        from collections import Counter
        key_image_counts = Counter(selected_key_images)
        for key_image, count in key_image_counts.items():
            if count > 1:
                indices_with_this_image = [idx for idx in selected_indices if dataset[idx].get("key_image", "") == key_image]
                print(f"  Key image '{key_image}' appears in indices: {indices_with_this_image}")
    
    # Generate the formatted list like labbench_benchmark.py
    print("\n# MicroVQA Fixed IDs for reproducible sampling (50 problems, prioritizing confocal/live-cell/patient data)")
    print("MICROVQA_FIXED_IDS = [")
    
    # Get the actual IDs from the dataset
    selected_ids = []
    for original_idx in selected_indices:
        example = dataset[original_idx]
        # Use a combination of original index and key_question hash for unique ID
        example_id = f"microvqa_{original_idx}"
        selected_ids.append(example_id)
        
        # Print with some context and key_image info
        question_preview = example["question"][:60].replace("\n", " ")
        key_image = example.get("key_image", "N/A")
        print(f'    "{example_id}",  # {question_preview}... (key_image: {key_image})')
    
    print("]")
    
    # Print summary statistics
    priority_count = len([item for item in scored_examples if item["original_idx"] in selected_indices and item["score"] > 0])
    print(f"\nSummary:")
    print(f"- Total selected: {len(selected_indices)}")
    print(f"- High priority (with keywords): {priority_count}")
    print(f"- Neutral/other: {len(selected_indices) - priority_count}")
    print(f"- Unique key_images: {len(unique_key_images)}")
    print(f"- Duplicate key_images: {duplicates}")
    
    return selected_indices

if __name__ == "__main__":
    indices = analyze_and_curate_microvqa()