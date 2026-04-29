"""
MicroVQA Adapter - Adapts MicroVQA benchmark for Biomni and SpatialAgent.
"""

import io
from typing import Dict, Any, List, Tuple, Optional
import datasets
from PIL import Image

from .base_adapter import BaseAdapter


# Fixed ID lists for reproducible sampling (50 problems)
MICROVQA_FIXED_IDS = [
    "microvqa_6", "microvqa_13", "microvqa_24", "microvqa_45", "microvqa_47",
    "microvqa_61", "microvqa_80", "microvqa_90", "microvqa_103", "microvqa_115",
    "microvqa_145", "microvqa_156", "microvqa_166", "microvqa_186", "microvqa_190",
    "microvqa_204", "microvqa_213", "microvqa_258", "microvqa_298", "microvqa_310",
    "microvqa_319", "microvqa_323", "microvqa_339", "microvqa_345", "microvqa_364",
    "microvqa_398", "microvqa_426", "microvqa_447", "microvqa_455", "microvqa_460",
    "microvqa_473", "microvqa_535", "microvqa_541", "microvqa_572", "microvqa_591",
    "microvqa_622", "microvqa_705", "microvqa_718", "microvqa_759", "microvqa_777",
    "microvqa_786", "microvqa_820", "microvqa_822", "microvqa_847", "microvqa_849",
    "microvqa_892", "microvqa_905", "microvqa_935", "microvqa_949", "microvqa_958",
    "microvqa_993",
]


class MicroVQAAdapter(BaseAdapter):
    """
    Adapter for MicroVQA benchmark (microscopy visual question answering).
    """

    def __init__(self, results_dir: str = None, split: str = "test"):
        super().__init__(results_dir)
        self.split = split
        self.dataset = None
        self.selected_ids = MICROVQA_FIXED_IDS

    def load_problems(self) -> Dict[str, Dict[str, Any]]:
        """Load MicroVQA dataset from HuggingFace."""
        if self._problems:
            return self._problems

        # Load the full dataset
        full_dataset = datasets.load_dataset("jmhb/microvqa", split=self.split)

        problems = {}
        for problem_id in self.selected_ids:
            idx = int(problem_id.split("_")[1])
            example = full_dataset[idx]

            # Collect all questions (up to 4)
            questions = []

            # Question 1 (main question)
            questions.append({
                "question": example["question"],
                "choices": example["choices"],
                "correct_index": example["correct_index"],
                "correct_answer": example["correct_answer"]
            })

            # Questions 2-4
            for q_num in [1, 2, 3]:
                q_key = f"question_{q_num}"
                choices_key = f"choices_{q_num}"
                correct_idx_key = f"correct_index_{q_num}"

                if q_key in example and example[q_key] is not None:
                    questions.append({
                        "question": example[q_key],
                        "choices": example[choices_key],
                        "correct_index": example[correct_idx_key],
                        "correct_answer": example[choices_key][example[correct_idx_key]]
                    })
                else:
                    questions.append({
                        "question": None,
                        "choices": None,
                        "correct_index": None,
                        "correct_answer": None
                    })

            problems[problem_id] = {
                "questions": questions,
                "images": example["images_list"],  # List of PIL images
                "key_question": example.get("key_question", ""),
                "key_image": example.get("key_image"),
                "image_caption": example.get("image_caption", ""),
                "num_valid_questions": len([q for q in questions if q["question"] is not None]),
                "original_idx": idx
            }

        self._problems = problems
        return problems

    def format_prompt(self, problem_id: str, problem_data: Dict[str, Any]) -> str:
        """Format MicroVQA problem as a prompt."""
        questions = problem_data["questions"]
        key_question = problem_data.get("key_question", "")
        image_caption = problem_data.get("image_caption", "")

        # Build questions text
        questions_text = ""
        for i, q_data in enumerate(questions):
            if q_data["question"] is not None:
                question_num = i + 1
                choices_text = "\n".join([
                    f"   ({chr(65+j)}) {choice}"
                    for j, choice in enumerate(q_data["choices"])
                ])
                questions_text += f"\nQuestion {question_num}: {q_data['question']}\nChoices:\n{choices_text}\n"

        # Build context
        context_info = ""
        if key_question:
            context_info += f"Key research question: {key_question}\n"
        if image_caption:
            context_info += f"Image description: {image_caption}\n"

        prompt = f"""You are analyzing microscopy images to answer visual question answering tasks.

{context_info}

I am providing you with microscopy image(s). Please analyze them carefully and answer ALL of the following questions.

{questions_text}

CRITICAL INSTRUCTIONS:
1. Focus ONLY on analyzing the provided microscopy images. Do NOT search PubMed, literature databases, or the web.
2. Use the `interpret_figure` tool to analyze each image, then answer the questions based on what you observe.
3. For each question, select the best answer from the given choices.
4. When you write your <conclude> block, you MUST put your answers FIRST, then analysis:

<conclude>
Question 1 answer: A
Question 2 answer: B
Question 3 answer: C
Question 4 answer: D

[Your brief analysis summary - AFTER the answers]
</conclude>

5. CRITICAL: Answers MUST come FIRST inside the conclude block, BEFORE any analysis text.
6. Replace A, B, C, D with your actual answer letters. Include ALL 4 questions.

DO NOT skip the answer format - your response will be marked incorrect if answers are not provided."""

        return prompt

    def get_images(self, problem_id: str, problem_data: Dict[str, Any]) -> List[Tuple[str, bytes]]:
        """Get images for a MicroVQA problem."""
        images = []
        image_list = problem_data.get("images", [])

        for i, img in enumerate(image_list):
            if img is not None:
                # Convert PIL Image to bytes
                if isinstance(img, Image.Image):
                    buffer = io.BytesIO()
                    img.save(buffer, format="PNG")
                    img_bytes = buffer.getvalue()
                    images.append((f"microscopy_image_{i+1}.png", img_bytes))

        return images

    def parse_response(self, response: str, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse agent response to extract answers."""
        num_questions = problem_data["num_valid_questions"]
        answers = self.extract_multiple_answers(response, num_questions)

        # Also try to extract answer text (not just letter)
        answer_texts = {}
        for q_num, letter in answers.items():
            q_idx = q_num - 1
            if q_idx < len(problem_data["questions"]):
                q_data = problem_data["questions"][q_idx]
                if q_data["choices"]:
                    letter_idx = ord(letter) - ord('A')
                    if 0 <= letter_idx < len(q_data["choices"]):
                        answer_texts[q_num] = q_data["choices"][letter_idx]

        return {
            "answers": answer_texts,
            "answer_indices": {q: ord(a) - ord('A') for q, a in answers.items()},
            "raw_response": response
        }

    def evaluate(self, problem_id: str, parsed_response: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate parsed response against ground truth."""
        problem = self.get_problem(problem_id)
        if not problem:
            return {
                "score": 0.0,
                "passed": False,
                "details": {},
                "error": f"Problem {problem_id} not found"
            }

        questions = problem["questions"]
        predicted_answers = parsed_response.get("answers", {})
        predicted_indices = parsed_response.get("answer_indices", {})

        question_results = []
        total_correct = 0
        total_valid = 0

        for i, q_data in enumerate(questions):
            if q_data["question"] is None:
                question_results.append({
                    "question_num": i + 1,
                    "skipped": True,
                    "reason": "No question provided"
                })
                continue

            total_valid += 1
            q_num = i + 1

            predicted_idx = predicted_indices.get(q_num)
            ground_truth_idx = q_data["correct_index"]
            ground_truth_answer = q_data["correct_answer"]

            correct = predicted_idx == ground_truth_idx if predicted_idx is not None else False
            if correct:
                total_correct += 1

            question_results.append({
                "question_num": q_num,
                "question": q_data["question"],
                "predicted_index": predicted_idx,
                "predicted_answer": predicted_answers.get(q_num, ""),
                "ground_truth_index": ground_truth_idx,
                "ground_truth_answer": ground_truth_answer,
                "correct": correct
            })

        score = total_correct / total_valid if total_valid > 0 else 0.0

        return {
            "score": score,
            "passed": score == 1.0,
            "details": {
                "total_questions": total_valid,
                "correct_answers": total_correct,
                "question_results": question_results
            },
            "error": None
        }
