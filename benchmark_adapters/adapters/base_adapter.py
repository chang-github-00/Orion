"""
Base adapter class for benchmark testing.
"""

import os
import re
import json
import base64
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
from datetime import datetime


class BaseAdapter(ABC):
    """
    Base class for adapting benchmarks to work with different agents.
    """

    def __init__(self, results_dir: str = None):
        self.results_dir = Path(results_dir) if results_dir else Path("./results")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._problems: Dict[str, Dict[str, Any]] = {}

    @abstractmethod
    def load_problems(self) -> Dict[str, Dict[str, Any]]:
        """Load benchmark problems."""
        pass

    @abstractmethod
    def format_prompt(self, problem_id: str, problem_data: Dict[str, Any]) -> str:
        """Format a problem into a prompt for the agent."""
        pass

    @abstractmethod
    def get_images(self, problem_id: str, problem_data: Dict[str, Any]) -> List[Tuple[str, bytes]]:
        """
        Get images for a problem.

        Returns:
            List of (filename, image_bytes) tuples
        """
        pass

    @abstractmethod
    def parse_response(self, response: str, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse agent response to extract answers.

        Returns:
            Dictionary with parsed answers in the format expected by evaluate()
        """
        pass

    @abstractmethod
    def evaluate(self, problem_id: str, parsed_response: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate the parsed response.

        Returns:
            Dictionary with score, passed, details, error
        """
        pass

    @property
    def problem_ids(self) -> List[str]:
        """Get list of available problem IDs."""
        if not self._problems:
            self._problems = self.load_problems()
        return list(self._problems.keys())

    def get_problem(self, problem_id: str) -> Dict[str, Any]:
        """Get problem data for a specific problem ID."""
        if not self._problems:
            self._problems = self.load_problems()
        return self._problems.get(problem_id, {})

    def image_to_base64(self, image_bytes: bytes) -> str:
        """Convert image bytes to base64 string."""
        return base64.b64encode(image_bytes).decode('utf-8')

    def save_result(self, problem_id: str, result: Dict[str, Any], agent_name: str):
        """Save evaluation result to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = self.results_dir / f"{agent_name}_{problem_id}_{timestamp}.json"
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)
        return result_file

    def extract_answer_letter(self, text: str) -> Optional[str]:
        """
        Extract answer letter (A, B, C, D, E, F, G) from text.
        Tries multiple patterns commonly used in agent responses.
        """
        # Pattern 0a: <solution>X</solution> tags (used by Biomni)
        match = re.search(r"<solution>\s*\(?([A-Ga-g])\)?\s*</solution>", text)
        if match:
            return match.group(1).upper()

        # Pattern 0b: "The answer is **(X)**" or "The answer is **X**" (markdown bold)
        match = re.search(r"[Tt]he answer is\s*\*\*\(?([A-Ga-g])\)?(?:\)?\*\*|:)", text)
        if match:
            return match.group(1).upper()

        # Pattern 0c: "The answer is (A)" or "The answer is A" (standard format)
        match = re.search(r"[Tt]he answer is\s*\(?([A-Ga-g])\)?", text)
        if match:
            return match.group(1).upper()

        # Pattern 1: Standalone bold answer at end of text like "**(A)**" (only if near end)
        match = re.search(r"\*\*\(([A-Ga-g])\)\*\*\s*$", text)
        if match:
            return match.group(1).upper()

        # Pattern 2: "Answer: A" or "Answer: (A)"
        match = re.search(r"[Aa]nswer:\s*\(?([A-Ga-g])\)?", text)
        if match:
            return match.group(1).upper()

        # Pattern 3: "I choose (A)" or "I select A"
        match = re.search(r"[Ii]\s+(?:choose|select)\s*\(?([A-Ga-g])\)?", text)
        if match:
            return match.group(1).upper()

        # Pattern 4: "Final answer: A" or "Final answer is A"
        match = re.search(r"[Ff]inal\s+answer[:\s]+\(?([A-Ga-g])\)?", text)
        if match:
            return match.group(1).upper()

        # Pattern 5: "(A)" at the start or after newline
        match = re.search(r"(?:^|\n)\s*\(([A-Ga-g])\)", text)
        if match:
            return match.group(1).upper()

        # Pattern 6: "A:" or "A." at the start
        match = re.search(r"(?:^|\n)\s*([A-Ga-g])[:.]", text)
        if match:
            return match.group(1).upper()

        # Pattern 7: Just a single letter on its own line
        match = re.search(r"(?:^|\n)\s*([A-Ga-g])\s*(?:$|\n)", text)
        if match:
            return match.group(1).upper()

        # Pattern 8: "most likely answer is **(X)" or "intended answer is **(X)"
        match = re.search(r"(?:most likely|intended|correct|best)\s+answer\s+is\s+\*\*\(?([A-Ga-g])\)?", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Pattern 9: Choice with checkmark like "**(C) Something** ✓" or "✓"
        match = re.search(r"\*\*\(?([A-Ga-g])\)?[^*]*\*\*\s*[✓✔]", text)
        if match:
            return match.group(1).upper()

        # Pattern 10: Last bold choice pattern "**(X) ChoiceText**" before </conclude> or end
        matches = list(re.finditer(r"\*\*\(([A-Ga-g])\)[^*]+\*\*", text))
        if matches:
            return matches[-1].group(1).upper()

        return None

    def extract_multiple_answers(self, text: str, num_questions: int) -> Dict[int, str]:
        """
        Extract multiple answers from text (for MicroVQA with 4 questions).

        Returns:
            Dict mapping question number (1-indexed) to answer letter
        """
        answers = {}

        # Pattern: "Question 1 answer: A" or "Q1: A" etc.
        # Handle markdown formatting like **Question 1 answer: E**
        for q_num in range(1, num_questions + 1):
            patterns = [
                # Standard formats with optional markdown ** formatting
                rf"\*?\*?[Qq]uestion\s*{q_num}\s*[Aa]nswer:\s*\*?\*?\s*\(?([A-Ea-e])\)?",
                rf"\*?\*?[Qq]uestion\s*{q_num}\s*[Aa]nswer:\s*([A-Ea-e])\b",
                rf"[Qq]{q_num}:\s*\(?([A-Ea-e])\)?",
                rf"[Qq]uestion\s*{q_num}:\s*\(?([A-Ea-e])\)?",
                rf"{q_num}\.\s*\(?([A-Ea-e])\)?",
                rf"{q_num}\)\s*\(?([A-Ea-e])\)?",
                # "Answer to Question 1: A" or "For Question 1: A"
                rf"[Aa]nswer\s*(?:to|for)?\s*[Qq]uestion\s*{q_num}:\s*\(?([A-Ea-e])\)?",
                # "Q1 answer: A" or "Q1. A"
                rf"[Qq]{q_num}\s*[Aa]nswer:\s*\(?([A-Ea-e])\)?",
                rf"[Qq]{q_num}\.\s*\(?([A-Ea-e])\)?",
                # Numbered list: "1. Answer: A" or "1) A"
                rf"(?:^|\n)\s*{q_num}[\.\)]\s*(?:[Aa]nswer:?\s*)?\(?([A-Ea-e])\)?",
                # "ANSWER: (E)" at end of Question N discussion (look for Q{n} context then answer)
                rf"[Qq]uestion\s*{q_num}[^Q]*?ANSWER:\s*\(?([A-Ea-e])\)?",
            ]

            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
                if match:
                    answers[q_num] = match.group(1).upper()
                    break

        return answers
