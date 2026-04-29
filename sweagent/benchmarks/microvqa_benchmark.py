from typing import Dict, Any, List
import datasets
import random
from .base_benchmark import BaseBenchmark

# Fixed ID lists for reproducible sampling (50 problems, prioritizing confocal/live-cell microscopy with some patient data)
# All examples have unique key_images to ensure diverse image content
MICROVQA_FIXED_IDS = [
    "microvqa_6",  # A microscopy image shows eukaryotic cells stained with marke...
    "microvqa_13", # A 72-year-old patient presents with a long-standing ocular mass...
    "microvqa_24",  # A confocal fluorescence microscopy image displays cultured h...
    "microvqa_45",  # A confocal fluorescence microscopy image of cultured human M...
    "microvqa_47",  # A confocal microscopy image of induced pluripotent stem cell...
    "microvqa_61",  # A confocal fluorescence microscopy image of HEK293T cells sh...
    "microvqa_80",  # A confocal microscopy image displays Ly6G+ neutrophil-derive...
    "microvqa_90",  # In a confocal microscopy image of cultured cells stained for...
    "microvqa_103",  # A confocal microscopy image displays cultured cells with mul...
    "microvqa_115",  # A confocal microscopy image displays eukaryotic cells with C...
    "microvqa_145",  # A confocal fluorescence microscopy image displays microglia ...
    "microvqa_156",  # A laser-scanning confocal fluorescence microscopy image of c...
    "microvqa_166",  # A confocal microscopy study compares gastric biopsy samples ...
    "microvqa_186",  # A confocal fluorescence microscopy image displays human cerv...
    "microvqa_190",  # Confocal fluorescence microscopy images of HEK293 cells tran...
    "microvqa_204",  # Confocal fluorescence microscopy images of fixed human neuro...
    "microvqa_213",  # An advanced fluorescence microscopy image of a eukaryotic ce...
    "microvqa_258",  # A confocal fluorescence microscopy image shows sections from...
    "microvqa_298",  # A confocal microscopy image of Caco-2 cells is stained with ...
    "microvqa_310",  # A laser-scanning confocal fluorescence microscopy image show...
    "microvqa_319",  # A confocal fluorescence microscopy image of cultured cells w...
    "microvqa_323",  # A confocal fluorescence microscopy image of cultured human c...
    "microvqa_339",  # A laser-scanning confocal fluorescence microscopy image of c...
    "microvqa_345",  # In a laser-scanning confocal fluorescence microscopy image o...
    "microvqa_364",  # A confocal fluorescence microscopy image of the ependymal ce...
    "microvqa_398",  # A laser-scanning confocal fluorescence microscopy image of a...
    "microvqa_426",  # A confocal fluorescence microscopy image displays two cell t...
    "microvqa_447",  # A live cell confocal microscopy image shows HeLa cells with ...
    "microvqa_455",  # A comparative analysis in microscopy involves one-photon, tw...
    "microvqa_460",  # Confocal microscopy images of transfected cells were obtaine...
    "microvqa_473",  # In images obtained through iterative immunostaining of cellu...
    "microvqa_535",  # A confocal fluorescence microscopy image displays cultured h...
    "microvqa_541",  # A confocal microscopy image compares three APOE variants (AP...
    "microvqa_572",  # A laser-scanning confocal fluorescence microscopy image of e...
    "microvqa_591",  # In a laser-scanning confocal fluorescence microscopy image o...
    "microvqa_622",  # In confocal microscopy images of eukaryotic cells tagged wit...
    "microvqa_705",  # A live-cell confocal microscopy image of ARF1EN-Halo and AP1...
    "microvqa_718",  # A tissue sample from a 23-year-old female patient was stained...
    "microvqa_759",  # A confocal fluorescence microscopy image displays both wild-...
    "microvqa_777",  # Images of migrasomes within eukaryotic cells were taken at i...
    "microvqa_786",  # In a study utilizing confocal microscopy, a 100 µm thick sli...
    "microvqa_820",  # Confocal microscopy images of transfected human cells were a...
    "microvqa_822",  # In confocal microscopy images of cultured cells, channel 0 r...
    "microvqa_847",  # A confocal microscopy image displays normal p+ cells in imag...
    "microvqa_849",  # Confocal microscopy images of iPSC human cell lines with dif...
    "microvqa_892",  # A confocal microscopy study examined three different APOE va...
    "microvqa_905",  # A confocal immunofluorescence microscopy image displays cult...
    "microvqa_935",  # In a confocal microscopy time-lapse study of human cells exp...
    "microvqa_949",  # In a confocal microscopy image of live HEK293 cells stained ...
    "microvqa_958",  # A confocal microscopy image of a brain biopsy from an indivi...
    "microvqa_993",  # A fluorescent microscopy image shows live cultured cells con...
]


def create_problem_statement(problem_data: Dict[str, Any]) -> str:
    """
    Create a problem statement for MicroVQA problem with 4 questions based on its data.
    
    Args:
        problem_data: Dictionary containing problem information with 4 questions
        
    Returns:
        str: Formatted problem statement with instructions for figure analysis
    """
    questions = problem_data["questions"]
    key_question = problem_data.get("key_question", "")
    image_caption = problem_data.get("image_caption", "")
    
    # Build all questions text
    questions_text = ""
    for i, q_data in enumerate(questions):
        if q_data["question"] is not None:
            question_num = i + 1
            choices_text = "\n".join([f"   ({chr(65+j)}) {choice}" for j, choice in enumerate(q_data["choices"])])
            questions_text += f"\nQuestion {question_num}: {q_data['question']}\nChoices:\n{choices_text}\n"
    
    # Build context information
    context_info = ""
    if key_question:
        context_info += f"Key research question: {key_question}\n"
    if image_caption:
        context_info += f"Image description: {image_caption}\n"
    
    template = f"""You are tasked with answering a microscopy visual question answering task with multiple questions. Your goal is to analyze the given microscopy images and answer ALL questions provided.

{context_info}
{questions_text}

Available resources:
- Microscopy or pathology images in your working directory (analyze the figures provided)

Instructions:
1. First, read ALL questions carefully to understand what information is being asked regarding the microscopy images.
2. Next, read and examine the figure images in your working directory carefully. The images may contain multiple microscopy views or different staining/imaging modalities. Try to see if you can answer any questions based on your initial observation, before using any tools.

If you cannot answer all questions based on initial observation, proceed to the next steps. 
3. Use the GUI image_viewer tool to inspect image details, zoom in on specific regions, examine different parts of the microscopy images, and identify subfigures or panels. If needed to compare multiple images, merge them into a single image file for side-by-side viewing.
4. Pay close attention to cellular structures, morphology, staining patterns, protein localization, and any quantitative features visible in the images.
5. If any question involves specific measurements or quantitative analysis, write code to perform image analysis or cell profiling using appropriate computational tools.
6. You can perform cell profiling to analyze:
   - Cellular features and morphology
   - Protein expression levels and distributions
   - Cell counting and density measurements
   - Colocalization analysis
   - Intensity measurements and quantifications
6. If you need additional information about microscopy techniques, cellular biology (go on human protein atlas to search for protein localization), or specific proteins/pathways (go on kegg database to search for pathways), go online to search for relevant scientific information.
7. Consider the scale, magnification, and imaging technique when making observations and measurements.
8. Based on your visual analysis, quantitative measurements, and background knowledge, answer ALL questions.
9. When you have determined the answers to all questions, return them in the following format:
   "Question 1 answer: A: [actual answer text]
   Question 2 answer: B: [actual answer text]
   Question 3 answer: C: [actual answer text]
   Question 4 answer: A: [actual answer text]
   **Task Completed**"

Analysis Guidelines:
- Examine cellular organelles, protein distributions, membrane structures, and other biological features mentioned in the questions
- Look for patterns in cell behavior, migration, division, or other dynamic processes if time-series data is available
- Use quantitative image analysis when questions require measurements (fluorescence intensity, cell size, colocalization coefficients, etc.)
- Cross-reference your observations with established knowledge of cellular biology, molecular biology, and microscopy techniques
- If multiple images or panels are shown, compare and contrast findings across different conditions or time points
- Consider experimental controls and compare treated vs untreated conditions if applicable
- Answer each question independently based on the same image analysis

Begin by examining the microscopy image files and then proceed with your detailed analysis to answer all questions using all available tools for image viewing, computational analysis, and information gathering.
Be efficient in your searches to minimize time spent. Don't perform double checking. Try limit the use of subagents within 4 times."""

    return template


class MicroVQABenchmark(BaseBenchmark):
    """
    MicroVQA benchmark implementation using jmhb/microvqa from HuggingFace.
    Filters for perception tasks with 4 questions each, prioritizing confocal/live-cell/patient data.
    Uses fixed list of 50 pre-selected questions for reproducibility.
    """
    
    def __init__(self, split: str = "test"):
        super().__init__()
        self.split = split
        self.dataset = None
        self.selected_ids = MICROVQA_FIXED_IDS
        
    def load_problems(self) -> Dict[str, Dict[str, Any]]:
        """Load MicroVQA dataset problems with fixed ID sampling, treating as 4-question problems."""
        if self.dataset is None:
            # Load the full dataset
            full_dataset = datasets.load_dataset("jmhb/microvqa", split=self.split)
            
            # Filter to pre-selected IDs and perception tasks only
            filtered_data = []
            selected_id_set = self.selected_ids
            
            for problem_id in selected_id_set:
                id = int(problem_id.split("_")[1])
                filtered_data.append((id, full_dataset[id]))
                     
            self.dataset = filtered_data
        
        problems = {}
        
        for original_idx, example in self.dataset:
            # Collect all 4 questions
            questions = []
            
            # Question 1 (main question)
            questions.append({
                "question": example["question"],
                "choices": example["choices"],
                "correct_index": example["correct_index"],
                "correct_answer": example["correct_answer"]
            })
            
            # Questions 2-4 (question_1, question_2, question_3)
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
                    # Add placeholder for missing questions to maintain 4-question structure
                    questions.append({
                        "question": None,
                        "choices": None,
                        "correct_index": None,
                        "correct_answer": None
                    })
            
            # Create single problem with all 4 questions using original index
            problem_id = f"microvqa_{original_idx}"
            problems[problem_id] = {
                "questions": questions,
                "image": example["images_list"],
                "key_question": example["key_question"],
                "key_image": example["key_image"],
                "image_caption": example.get("image_caption", ""),
                "num_valid_questions": len([q for q in questions if q["question"] is not None]),
                "original_idx": original_idx
            }
        
        return problems
    
    def evaluate(self, problem_id: str, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate VQA solution for all 4 questions in the problem.
        
        Args:
            problem_id: Problem identifier
            input_dict: Should contain "answers" list with answer for each question
            
        Returns:
            Evaluation results with accuracy score for all questions
        """
        problem = self.get_problem(problem_id)
        if not problem:
            return {
                "score": 0.0,
                "passed": False,
                "details": {},
                "error": f"Problem {problem_id} not found"
            }
        
        questions = problem["questions"]
        predicted_answers_dict = input_dict.get("answers", {})
        predicted_indices_dict = input_dict.get("answer_indices", {})
        
        # Evaluate each question
        question_results = []
        total_correct = 0
        total_valid_questions = 0
        
        for i, q_data in enumerate(questions):
            if q_data["question"] is None:
                # Skip invalid questions
                question_results.append({
                    "question_num": i + 1,
                    "skipped": True,
                    "reason": "No question provided"
                })
                continue
            
            total_valid_questions += 1
            
            # Get answers for this question (question numbers are 1-indexed)
            question_num = i + 1
            predicted_answer = predicted_answers_dict.get(question_num, "").strip() if isinstance(predicted_answers_dict.get(question_num), str) else ""
            predicted_index = predicted_indices_dict.get(question_num)
            
            ground_truth_index = q_data["correct_index"]
            ground_truth_answer = q_data["correct_answer"].strip()
            choices = q_data["choices"]
            
            # Determine if answer is correct
            correct_index = False
            correct_answer = False
            
            if predicted_index is not None:
                # If index provided, check if it matches
                correct_index = predicted_index == ground_truth_index
                
            if predicted_answer is not None and predicted_answer != "":
                # If text answer provided, check exact match with correct answer
                correct_answer = (predicted_answer.lower() == ground_truth_answer.lower())
            
            if correct_index or correct_answer:
                total_correct += 1
            
            question_results.append({
                "question_num": i + 1,
                "question": q_data["question"],
                "predicted_answer": predicted_answer,
                "predicted_index": predicted_index,
                "ground_truth_answer": ground_truth_answer,
                "ground_truth_index": ground_truth_index,
                "choices": choices,
                "correct": correct_index or correct_answer
            })
        
        # Calculate overall score
        score = total_correct / total_valid_questions if total_valid_questions > 0 else 0.0
        passed = score == 1.0  # All questions must be correct
        
        return {
            "score": score,
            "passed": passed,
            "details": {
                "total_questions": total_valid_questions,
                "correct_answers": total_correct,
                "question_results": question_results,
                "key_question": problem.get("key_question", ""),
                "image_caption": problem.get("image_caption", "")
            },
            "error": None
        }
    
    def get_input_format(self) -> Dict[str, str]:
        """Return expected input format for MicroVQA with 4 questions."""
        return {
            "answers": "dict - Dictionary with question numbers as keys (1,2,3,4) and answer text as values",
            "answer_indices": "dict - Dictionary with question numbers as keys (1,2,3,4) and choice indices as values (optional if answers provided)"
        }
    
    def get_output_format(self) -> Dict[str, str]:
        """Return evaluation output format for MicroVQA with 4 questions."""
        return {
            "score": "float - Overall accuracy score (correct answers / total valid questions)",
            "passed": "bool - Whether all questions are answered correctly",
            "details": "dict - Contains results for each question, total counts, and metadata",
            "error": "str - Error message if evaluation failed"
        }
    
    def get_problem_statement(self, problem_data: Dict[str, Any]) -> str:
        """
        Generate a problem statement for a MicroVQA problem.
        
        Args:
            problem_data: Dictionary containing the problem information
            
        Returns:
            str: Formatted problem statement with instructions for microscopy image analysis
        """
        return create_problem_statement(problem_data)
    
    def get_selected_ids(self) -> List[str]:
        """Return the list of selected IDs for reproducibility."""
        return self.selected_ids