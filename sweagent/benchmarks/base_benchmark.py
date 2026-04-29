from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pathlib import Path
import json


class BaseBenchmark(ABC):
    """
    Parent class for benchmark loading and evaluation.
    """
    
    def __init__(self, benchmark_path: Optional[str] = None):
        self.benchmark_path = Path(benchmark_path) if benchmark_path else None
        self._problem_ids: List[str] = []
        self._problems: Dict[str, Dict[str, Any]] = {}
        
    @abstractmethod
    def load_problems(self) -> Dict[str, Dict[str, Any]]:
        """
        Load benchmark problems from data source.
        
        Returns:
            Dict mapping problem_id to problem data
        """
        pass
    
    @abstractmethod
    def evaluate(self, problem_id: str, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a solution for a given problem.
        
        Args:
            problem_id: Identifier for the problem
            input_dict: Input data/solution to evaluate
            
        Returns:
            Dictionary containing evaluation results
        """
        pass
    
    @property
    def problem_ids(self) -> List[str]:
        """Get list of available problem IDs."""
        if not self._problem_ids:
            self._problem_ids = list(self.load_problems().keys())
        return self._problem_ids
    
    def get_problem(self, problem_id: str) -> Dict[str, Any]:
        """Get problem data for a specific problem ID."""
        if not self._problems:
            self._problems = self.load_problems()
        return self._problems.get(problem_id, {})
    
    def get_input_format(self) -> Dict[str, str]:
        """
        Return expected input dictionary format.
        
        Returns:
            Dictionary describing expected input fields and types
        """
        return {
            "solution": "str - The solution/answer to evaluate",
            "metadata": "dict - Optional metadata for the solution"
        }
    
    def get_output_format(self) -> Dict[str, str]:
        """
        Return evaluation output dictionary format.
        
        Returns:
            Dictionary describing output fields and types
        """
        return {
            "score": "float - Numerical score for the solution",
            "passed": "bool - Whether the solution passes the benchmark",
            "details": "dict - Additional evaluation details",
            "error": "str - Error message if evaluation failed"
        }