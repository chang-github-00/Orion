from typing import Dict, Any, List
import datasets
from .base_benchmark import BaseBenchmark


class BioMazeBenchmark(BaseBenchmark):
    """
    BioMaze benchmark implementation using haitengzhao/BioMaze from HuggingFace.
    Filters for: Inquiry Type == "Perturbed", split = "Openended", 
    biocategory in ["Human Diseases", "Metabolism", "Cellular Processes"],
    and keeps only the first 100 questions.
    """
    
    def __init__(self, max_problems: int = 100):
        super().__init__()
        self.max_problems = max_problems
        self.dataset = None
        
    def load_problems(self) -> Dict[str, Dict[str, Any]]:
        """Load BioMaze dataset problems with specified filters."""
        if self.dataset is None:
            # Load the full open-ended split
            full_dataset = datasets.load_dataset("haitengzhao/BioMaze", split="Openended")
            
            # Apply filters
            filtered_data = []
            for example in full_dataset:
                if (example["Inquiry Type"] == "Perturbed" and
                    example["biocategory"] in ["Human Diseases", "Metabolism", "Cellular Processes"]):
                    filtered_data.append(example)
                    
                    # Stop when we reach the limit
                    if len(filtered_data) >= self.max_problems:
                        break
            
            self.dataset = filtered_data
        
        problems = {}
        for idx, example in enumerate(self.dataset):
            problem_id = f"biomaze_{idx}"
            problems[problem_id] = {
                "question": example["question"],
                "answer": example["answer"],
                "abs_id": example["abs_id"],
                "inquiry_type": example["Inquiry Type"],
                "extra_condition": example["Extra Condition"],
                "investigation_target": example["Investigation Target"],
                "biocategory": example["biocategory"],
                "biosubcategory": example["biosubcategory"]
            }
        
        return problems
    
    def evaluate(self, problem_id: str, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Placeholder for model-as-judge evaluation.
        
        Args:
            problem_id: Problem identifier
            input_dict: Should contain "answer" key with predicted answer
            
        Returns:
            Evaluation results - to be implemented with model-as-judge
        """
        problem = self.get_problem(problem_id)
        if not problem:
            return {
                "score": None,
                "passed": None,
                "details": {},
                "error": f"Problem {problem_id} not found"
            }
        
        predicted_answer = input_dict.get("answer", "").strip()
        ground_truth = problem["answer"].strip()
        
        return {
            "score": None,
            "passed": None,
            "details": {
                "predicted_answer": predicted_answer,
                "ground_truth": ground_truth,
                "question": problem["question"],
                "biocategory": problem["biocategory"],
                "biosubcategory": problem["biosubcategory"],
                "abs_id": problem["abs_id"]
            },
            "error": "Evaluation requires model-as-judge implementation"
        }
    
    def get_input_format(self) -> Dict[str, str]:
        """Return expected input format for BioMaze."""
        return {
            "answer": "str - The predicted answer to the biomedical question"
        }
    
    def get_output_format(self) -> Dict[str, str]:
        """Return evaluation output format for BioMaze."""
        return {
            "score": "None - To be implemented with model-as-judge",
            "passed": "None - To be implemented with model-as-judge", 
            "details": "dict - Contains answers, question, and metadata",
            "error": "str - Error message if evaluation failed"
        }