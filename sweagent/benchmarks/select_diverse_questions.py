#!/usr/bin/env python3
import json
import re

# Load the results file
with open('reference_results/claude-sonnet-4-5_temp0.0_run1_DbQA.json', 'r') as f:
    data = json.load(f)

# Extract hard questions (incorrect ones that don't mention DisGeNet or OMIM)
hard_questions_by_subset = {}

for question_id, result in data.get('results', {}).items():
    # Check if the question is incorrect
    if result.get('correct') == False:
        # Check if it mentions DisGeNet or OMIM
        instance_text = result.get('instance', '')
        input_text = result.get('input', '')
        
        if not ('DisGeNet' in instance_text or 'OMIM' in instance_text or 'DisGeNet' in input_text or 'OMIM' in input_text):
            # Extract question details
            question_match = re.search(r"question='([^']+)'", instance_text)
            question_text = question_match.group(1) if question_match else "Question text not found"
            
            subset = result.get('subset')
            if subset not in hard_questions_by_subset:
                hard_questions_by_subset[subset] = []
            
            hard_questions_by_subset[subset].append({
                'id': question_id,
                'subset': subset,
                'correct': result.get('correct'),
                'question': question_text,
                'instance': instance_text
            })

# Print distribution
print("Available hard questions by subset:")
total_available = 0
for subset, questions in hard_questions_by_subset.items():
    print(f"  {subset}: {len(questions)}")
    total_available += len(questions)
print(f"Total available: {total_available}")

# Select 50 questions with good distribution
selected_questions = []
questions_per_subset = max(1, 50 // len(hard_questions_by_subset))  # At least 1 from each

# First pass: get questions_per_subset from each category
for subset, questions in hard_questions_by_subset.items():
    num_to_take = min(questions_per_subset, len(questions))
    selected_questions.extend(questions[:num_to_take])

# Second pass: fill remaining slots from categories with most questions
remaining_slots = 50 - len(selected_questions)
if remaining_slots > 0:
    # Sort subsets by number of available questions (descending)
    sorted_subsets = sorted(hard_questions_by_subset.items(), key=lambda x: len(x[1]), reverse=True)
    
    for subset, questions in sorted_subsets:
        if remaining_slots <= 0:
            break
        
        # How many already selected from this subset?
        already_selected = len([q for q in selected_questions if q['subset'] == subset])
        available_remaining = len(questions) - already_selected
        
        if available_remaining > 0:
            num_to_take = min(remaining_slots, available_remaining)
            selected_questions.extend(questions[already_selected:already_selected + num_to_take])
            remaining_slots -= num_to_take

# Display final selection
print(f"\nSelected {len(selected_questions)} hard questions:")
print("\nFinal distribution:")
subset_counts = {}
for q in selected_questions:
    subset = q['subset']
    subset_counts[subset] = subset_counts.get(subset, 0) + 1

for subset, count in sorted(subset_counts.items()):
    print(f"  {subset}: {count}")

print("\nSelected Questions:")
print("=" * 80)
for i, q in enumerate(selected_questions, 1):
    print(f"{i}. ID: {q['id']}")
    print(f"   Subset: {q['subset']}")
    print(f"   Question: {q['question']}")
    print(f"   Correct: {q['correct']}")
    
    # Extract a brief description from the question text
    question_desc = q['question']
    if len(question_desc) > 100:
        question_desc = question_desc[:100] + "..."
    print(f"   Description: {question_desc}")
    print()

print("\nSummary of selected question IDs:")
for i, q in enumerate(selected_questions, 1):
    print(f"{i}. {q['id']} ({q['subset']})")