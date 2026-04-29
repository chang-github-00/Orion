from typing import Dict, Any, List
import datasets
import random
from .base_benchmark import BaseBenchmark

# Fixed ID lists for reproducible sampling (50 problems each, uniform random sampling with seed=42)
DBQA_FIXED_IDS = [
    "2cb34f38-c03c-4ea8-ad0f-1a5e7e90beb2",  # dga_task (DisGeNet/OMIM)
    "2b9f40b5-28e6-4e78-9a5f-1af354fb9316",  # dga_task (DisGeNet/OMIM) - pending verification
    "3c44bd92-e02a-4829-9156-b1df56be9174",  # gene_location_task
    "6e71f9d4-b713-4b9b-8425-0ee9a354f6dc",  # gene_location_task
    "4417ac8d-c6b3-445d-8b97-c59034509b88",  # gene_location_task
    "dcafe811-88fc-41c3-9079-9c46402b68dd",  # gene_location_task
    "38271723-3413-469b-8ec7-f488b416fd8e",  # mirna_targets_task
    "6f08a582-4a08-4109-8e15-6a8b0b60c253",  # mirna_targets_task
    "2172fa38-8e16-4f62-b936-84dac15794cf",  # mirna_targets_task
    "42589b6e-d0c6-4520-a2d9-46057597abd5",  # mirna_targets_task
    "96dd97d9-f13a-46a1-b1ec-817ccec3998d",  # mirna_targets_task
    "013805c0-a3fc-4cb9-b038-7ac6ed37cfe6",  # mouse_tumor_gene_sets
    "de5390af-6ef8-4f20-83b1-0513e698a23a",  # mouse_tumor_gene_sets
    "273c8c38-8794-4210-b654-28c7b464e8d2",  # mouse_tumor_gene_sets
    "183c2eb3-3f74-4d91-afd8-a34c2e698aa1",  # mouse_tumor_gene_sets
    "3e834859-cacb-4b36-8cd5-7a326e2ca60c",  # oncogenic_signatures_task
    "7827cf73-61aa-4c5e-8496-e9a5574fd76c",  # oncogenic_signatures_task
    "40817d24-8f44-4b62-bc9e-0fbdffda22ec",  # oncogenic_signatures_task
    "7849c4df-5bc8-4650-9098-02d9046164b7",  # oncogenic_signatures_task
    "70bf8bd5-d674-4585-8325-a92eca932545",  # oncogenic_signatures_task
    "1d156edf-a955-4732-a7dc-d77c6f590bc2",  # tfbs_GTRD_task
    "d54547c3-373b-4e87-885b-0f86483a7d19",  # tfbs_GTRD_task
    "74471e41-ceb0-4353-86a2-c14677101056",  # tfbs_GTRD_task
    "1abbd6a8-ce09-4fac-a057-c74d4efab4f2",  # tfbs_GTRD_task
    "16113bd0-2f47-4d52-83a9-e5483f914e34",  # tfbs_GTRD_task
    "989bd239-7181-4a99-b242-8751238023a9",  # variant_from_sequence_task
    "fa57ad0e-5fb7-4a5f-9032-f3eb8d130f03",  # variant_from_sequence_task
    "214c0f76-f6ca-4fb3-8ed5-8c02f8e09cfb",  # variant_from_sequence_task
    "e9491b16-8f4a-4b6d-9268-7d8f1ed3d026",  # variant_from_sequence_task
    "6caa5ca6-8a2a-4180-8013-235edcbd2964",  # variant_from_sequence_task
    "52633227-8b91-4550-86a6-78e6b7034e65",  # variant_multi_sequence_task
    "4acafecc-4099-4a02-bdc7-55c69753eb3e",  # variant_multi_sequence_task
    "1cb80332-4b42-41c9-8c39-8ab2db3fd09b",  # variant_multi_sequence_task
    "2f3799fb-5ad9-4864-86cf-62e5b45bd97f",  # variant_multi_sequence_task
    "fd7173d0-4f31-4f02-8e60-f3054f0ac2ff",  # variant_multi_sequence_task
    "92c41257-5801-4068-9055-5249e4e6ea4d",  # variant_multi_sequence_task
    "44de64da-6379-40af-b907-ae764a8c8740",  # variant_multi_sequence_task
    "79cdbe61-4311-441e-8a50-f53b57390a6e",  # variant_multi_sequence_task
    "3bfe209d-c068-48cd-b962-0e6c1cba2c69",  # variant_multi_sequence_task
    "8be984ec-edba-48a6-aab9-5d6980421fb2",  # variant_multi_sequence_task
    "9018d665-89e9-4ee9-b583-6fe9ae57a5c9",  # vax_response_task
    "94fdf213-8ec9-4d11-8c7c-728c69d1e7e7",  # vax_response_task
    "be2f3876-95be-46af-96de-737b007ae573",  # vax_response_task
    "2b5acf2a-b467-4103-9917-18bd5bfc5809",  # vax_response_task
    "749fa02f-d3e4-4c65-b25d-adee88dae0a1",  # vax_response_task
    # safely excluded viral_ppi_task due to data issues
    # "8b837dac-c6d3-4f49-aa38-cc141c625708",  # viral_ppi_task
    # "bc2acb68-69a7-4bbe-9b62-3f4b6ddec8ad",  # viral_ppi_task
    # "959e24de-f6c1-479d-9c8b-c4d1318e1812",  # viral_ppi_task
    # "c407b209-4033-4480-bda7-0696c3406376",  # viral_ppi_task
    # "136d478f-4576-41a2-a8ee-77e115ce7b59"   # viral_ppi_task
    "9f1f11ff-f91a-4da1-a8a6-cd3167019af9",    # viral_ppi_task
    "718f88e8-4301-41cc-965a-bb2005190dca",    # viral_ppi_task
    "af95e496-d1d1-458a-8869-0fb1a10bce14",    # viral_ppi_task
    "b2a32bae-6c4a-4bcf-8262-79c946ba08fc",    # viral_ppi_task
    "e1f8fa00-1420-4c8b-974b-310edf54a63c"     # viral_ppi_task
]

LITQA2_FIXED_IDS = [
    "cdc80639-dc21-4337-bccc-d61d9aec6560",
    "78a2c1d2-f035-4c7d-a7ee-40dfd95ca88a",
    "5b6d6f82-a585-4aa8-9fe6-e7d35f7cb2ae",
    "4d11258d-ee8c-4bc7-91a8-613c7a41f139",
    "c3816cb5-8c87-4946-b133-43f415ab6b2a",
    "a73b2c2d-a3ac-49e6-8e2e-44b4c1e6de94",
    "c75879f4-9329-4594-8f6a-c4d421f2439f",
    "2c3ba95c-47d5-4798-9911-ffdb11c940e4",
    "5049c648-b1bb-4624-8824-9d93dfb04e51",
    "634f6745-f3b3-4cb1-9859-96ffb954b98a",
    "b8ec372b-ae29-473e-96bc-86ff1ead24ea",
    "c9baf8e0-c4c7-4ba3-b5c4-18e9af8b2df1",
    "ea4ce240-2864-4ee5-9ffc-2dbda0f8f550",
    "653635b7-3bc6-4a7b-98c7-c02038c0e928",
    "5a9c6697-a65c-49c0-9e02-38b2a276fde7",
    "a1d01019-d2b1-4619-92ec-7ea38578819f",
    "8c833521-56c4-458d-8c65-2bbf66190cae",
    "59745f75-52bf-4815-905c-3dfad1ef8923",
    "a45c277e-55d9-4e7f-b1de-37fc2e19daf6",
    "f7346ea0-5f1b-45e9-a1d6-493c754159c1",
    "5c808548-92c4-4ae7-990c-e2df81e3c2ae",
    "b1d5a5f5-6e89-4dfb-b60d-5a9824b015f3",
    "b2a0249b-2850-4576-8b78-8408c1e47324",
    "7a42c784-7ae0-48fe-a71f-0a547b8fabb3",
    "dd29920d-cb70-440f-961c-3e1103776c4f",
    "28ebecdf-949e-4d20-aca9-5989b7a9d6e9",
    "c9bdb9b5-28c1-44da-93b6-b1fc9d8bf369",
    "7d2c8d44-ecf3-40d2-ab69-b6195c46ffe9",
    "8af900bb-5794-40db-910e-10d5857ce5bd",
    "ebe57888-662f-488f-ade1-c0aaffe638b1",
    "8d7fa642-ee46-4a13-8ea9-61cc2d4f4ddd",
    "12321eab-6ad6-4218-8815-18bc51c14544",
    "c246753c-27d2-4ae4-8630-b9b4077ba6f6",
    "ef07d562-fc18-43c9-8201-7a189d76eeb9",
    "c758f685-ba4a-4bf0-bd85-567c60ff1508",
    "58b39fab-337b-452d-b74f-84f9a188ce88",
    "e763edaa-b112-460a-a564-d58a6685e639",
    "7975ddb0-a784-4f85-a297-c80e1cb5dcf2",
    "f5a84803-3917-43eb-801b-8dc0c5400da1",
    "ca4c9d21-b842-4875-9a6a-bcb9f6c55073",
    "10cece36-a507-4a93-9600-13f3e0e677f8",
    "100b570f-1c4f-4214-8402-f1b15f9989b4",
    "564e715f-8d30-410b-bdb5-0dc5206589a7",
    "cff68274-4bbe-4fa0-a181-36a9af3cc0f1",
    "a6622141-68d6-418f-8e30-7a5eff3d4fa8",
    "c6e11fac-8f9c-4cf1-aa6e-4d25731ba74f",
    "658f7050-d137-477e-8693-26609080cecd",
    "850f86d3-0139-43df-89fd-e606c30aaa8b",
    "3f5bae15-bd5d-43e3-8e5e-944b1e533529",
    "55187fb4-e7ee-4027-b74f-cab50f328442"
]

FIGQA_FIXED_IDS = [
    "3eaf6442-3af5-40d0-a1e1-63fed8c76605",
    "be4d8965-12f6-4c5c-a5fa-39078a788fe1",
    "f28a0d0f-e528-4528-a318-b0d448ed1cd5",
    "c9b7845d-8b80-48cb-88df-b30855488682",
    "cd05a891-29a6-4008-98eb-a185b84480ec",
    "19b4b469-547f-4003-a89e-64601bde50e1",
    "a9d3b255-4c2d-491d-af95-57015244d8d4",
    "31fb6139-7b4e-4aa0-b31b-f8c07103c2ca",
    "b24f7819-2399-4efe-b9a4-e1ea20d0e4f8",
    "a0e648ad-9a45-423c-83f2-e4a295193208",
    "52ac32f0-43a4-4ae2-8fd4-30de507a1850",
    "13a8c96e-cc1c-451e-a608-f2304fa54cea",
    "3c8060a8-5126-46ff-98f4-2a368ba39db5",
    "86270aa4-bed1-40a8-b13f-dd6f9378bd70",
    "54304831-6a8f-4b7e-9371-1b6f64a18bf2",
    "6ea01e8a-9055-453a-8d28-1f4d898592df",
    "a3e85ee0-873c-4908-ad4d-dc70d2323e90",
    "80b86c3e-bee1-4347-83b5-65064903d7d3",
    "cf0c28fc-0fc5-4e5f-b9ef-491f650f7e02",
    "a19cb5c0-7625-40fd-be7a-2de9a76552a7",
    "1780adbf-0d7c-4952-be10-a3a8ca8be109",
    "7e6bde77-a0bc-4560-9e3f-ca1945f7460b",
    "2491a1bd-3b99-4d68-9ae6-482e015bc1cf",
    "409b4019-3dc9-49eb-b7d3-670f641d2736",
    "c0028d27-8d75-4168-bd71-1309f62e9b8a",
    "9e7fb49d-b852-4574-b098-4925a41d9c91",
    "c7dac7b9-dcc2-40a6-ba19-127a8d617034",
    "354642a0-8ebc-4667-9292-f7d288c38224",
    "e3d08cbf-e55b-4ea0-8a68-f762bb573478",
    "ea1f401a-3f6a-4409-b82b-53eab8bab7b9",
    "2eb086de-1a68-4c00-b8a4-84bbbeddeb54",
    "93cf5192-5b25-4bbc-b1f5-bc9bf9647a03",
    "872aab39-35ce-4ffc-861c-0967a6b97eb2",
    "d5ae9673-7ea0-47b6-9249-b450a3721a48",
    "5e7f5ee7-9469-405a-910d-aecd090ca206",
    "9c496540-20c9-4099-b290-588581dbe99d",
    "c9836f1b-6fd4-446b-b418-bc0713646dde",
    "b588f737-2582-4d2b-9b1e-eeaaf2bba803",
    "3c91573c-1e4f-49d4-a43d-b707d50a9ccd",
    "f6c3ca2a-e13d-4f26-8bde-c4be8bdaa04b",
    "493feff6-32f2-47f4-8c04-c51041bf9613",
    "a1fc1774-0f3a-423d-9472-773702032e12",
    "f6b475f0-dcfc-4a9c-929d-92c31377bf05",
    "89616010-14fe-46f6-a294-97deafe66647",
    "934ff2e6-fd04-4ae3-93a8-8fac7eb6e5a6",
    "a4d0122e-441a-422d-ac07-a472b4fe78f8",
    "d8070972-3c9e-441d-942b-ddd053472ab0",
    "c8b7bc69-de72-49f4-9cf6-1d202f5bb6b1",
    "8e16e8ab-d83f-426c-b355-f3ed79eeb575",
    "93551a52-6b22-4141-8ec9-c45db17d3e07"
]


def create_problem_statement(problem_data: Dict[str, Any]) -> str:
    """
    Create a problem statement for each Lab-Bench problem based on its type and data.
    
    Args:
        problem_data: Dictionary containing problem information including split type
        
    Returns:
        str: Formatted problem statement with instructions specific to the dataset type
    """
    split_type = problem_data.get("split", "").lower()
    
    if split_type == "dbqa":
        return _create_dbqa_statement(problem_data)
    elif split_type == "litqa2":
        return _create_litqa_statement(problem_data)  
    elif split_type == "figqa":
        return _create_figqa_statement(problem_data)
    else:
        raise ValueError(f"Unknown split type: {split_type}")


def _create_dbqa_statement(problem_data: Dict[str, Any]) -> str:
    """Create problem statement for DBQA (Database Question Answering) tasks."""
    question = problem_data["question"]
    choices = problem_data["choices"]
    
    choices_text = "\n".join([f"({chr(65+i)}) {choice}" for i, choice in enumerate(choices)])
    
    template = f"""You are tasked with answering a database question. Your goal is to select the correct answer from the given choices by searching databases and other reliable sources.

You are allowed to use the chromium subagent to search databases and websites for accurate information to answer the question.

Question: {question}

Choices:
{choices_text}

Instructions:
1. Use the chromium browser to search relevant databases and sources
2. Carefully analyze the information you find. You could also use coding if necessary.
3. Select the answer that best matches the evidence from your search
4. When you have determined the correct answer, return it in the following format: "The answer is A: [actual answer text]. **Task Completed**"
5. Principles to follow during your research:
    Be efficient in your searches to minimize time spent. Don't perform double checking. Try limit the use of subagents within 4 times.
    Rule out wrong choices and choose the most likely one.

Helpful Database Navigation Instructions:

DisGeNet: `https://www.disgenet.org/`
- Scroll down to see search bar to find genes associated with specific diseases. 
- Ignore the placeholders they will clear when typing. Directly type in disease names or IDs. Just type and wait.
- Wait for a few seconds and there will be a drop down menu with suggested content, click on tickbox ☐ to select the right ones. Click on search button (between select all and clear all) to proceed. Select show 30 entries. 
- Clear all before typing in a new query.

OMIM: `https://omim.org/`
- Use the search bar at the top to find genes or diseases. Click on the search results

Gene Transcription Regulation Database: `https://gtrd.biouml.org/`
- Press start and wait for the page to load.
- Find the search bar for your query type (genome browser, transcription factor, or advanced search for binding sites). Type in parameters and run. Wait for results to load.
- Click on Gene symbols to rank them alphabetically. browse page by page to find all genes.

Mouse Genome Informatics: `https://www.mousemine.org/mousemine/begin.do`
- Use the search bar to find genes, or MP id. 

Gene Set Browser: `https://www.gsea-msigdb.org/gsea/msigdb/human/search.jsp`
- Use the search bar to find gene sets by name or description. Click on the gene set names to view details.
- All Ensembl genes and oncogenic genes are supported.
- Click on corresponding links to formats such as xml, json to download gene set files.

UniProt Browser: `https://www.uniprot.org/`
- Use the search bar to find proteins by name, gene, or accession number. Click on the search results to view detailed protein information.
- Use BLAST tool to search about protein sequences. If you want to know the name of a protein sequence, click on BLAST, paste the sequence into the text box. 
    - If there is an exact match, there will be a immediate hint of the protein ID. 
    - If there is no exact match, click on "Run BLAST" button at the bottom of the page to start searching. Wait for the results to load, then click on the top hit to view detailed information about the protein. It takes around 10 minutes to get the results. Exit the subagent and come back later after sleeping for a while.
- Click on variant page to browse known variants of the protein with information from ClinVar. The variants are sorted by position and needs scrolling to see all information.

If you need to search other databases or websites, feel free to do so. Use google search to find relevant information.

Begin your research and analysis now."""

    return template


def _create_litqa_statement(problem_data: Dict[str, Any]) -> str:
    """Create problem statement for LitQA (Literature Question Answering) tasks."""
    question = problem_data["question"]
    choices = problem_data["choices"]
    sources = problem_data.get("sources", [])
    
    choices_text = "\n".join([f"({chr(65+i)}) {choice}" for i, choice in enumerate(choices)])
    sources_text = "\n".join([f"- {source}" for source in sources]) if sources else "No specific sources provided"
    
    template = f"""You are tasked with answering a literature-based question. Your goal is to select the correct answer from the given choices based on the literature available at the provided source websites.

Question: {question}

Choices:
{choices_text}

Sources to consult:
{sources_text}

Instructions:
1. Browse and read the literature available at the provided source websites
2. Analyze the content to understand the context and find relevant information
3. Base your answer selection on the evidence found in the literature
4. Select the choice that best aligns with the information from the sources
5. When you have determined the correct answer, return it in the following format: "The answer is A: [actual answer text]. **Task Completed**"

Begin by browsing the provided sources and analyzing the literature."""

    return template


def _create_figqa_statement(problem_data: Dict[str, Any]) -> str:
    """Create problem statement for FigQA (Figure Question Answering) tasks."""
    question = problem_data["question"]
    choices = problem_data["choices"]
    sources = problem_data.get("sources", [])
    
    choices_text = "\n".join([f"({chr(65+i)}) {choice}" for i, choice in enumerate(choices)])
    sources_text = "\n".join([f"- {source}" for source in sources]) if sources else "No additional sources provided"
    
    template = f"""You are tasked with answering a figure-based question. Your goal is to select the correct answer from the given choices by analyzing the image in your working directory and optionally consulting the provided literature sources.

Question: {question}

Choices:
{choices_text}

Available resources:
- figure.jpg in your working directory (primary source) This image is collected from the following source(s):
{sources_text if sources else ""}

Instructions:
The figure A/B/C/D/etc. mentioned in the question refers to subfigures within the figure.jpg file. The label of each subfigure is indicated at the top-left corner of the respective subfigure.
1. First, read the figure.jpg file in your working directory carefully, focus on mentioned subfigures, use GUI image_viewer to check details, understand legends and answer the question. 
2. Select the answer choice that best matches your analysis of the image and supporting literature
3. When you have determined the correct answer, return it in the following format: "The answer is A: [actual answer text]. **Task Completed**"

Begin by examining the image file and then proceed with your analysis."""

    return template


class LabBenchBenchmark(BaseBenchmark):
    """
    Lab-Bench benchmark implementation using futurehouse/lab-bench from HuggingFace.
    Supports splits: dbqa, litqa2, figqa with configurable split selection.
    Converts to multiple choice format using ideal + distractors.
    Uses fixed lists of 50 pre-selected questions per split for reproducibility.
    """
    
    def __init__(self, split: str = "DbQA"):
        super().__init__()
        if split.lower() not in ["dbqa", "litqa2", "figqa"]:
            raise ValueError(f"Split must be one of ['dbqa', 'litqa2', 'figqa'], got {split}")
        
        # Map to actual config names and fixed ID lists
        split_mapping = {
            "dbqa": ("DbQA", DBQA_FIXED_IDS),
            "litqa2": ("LitQA2", LITQA2_FIXED_IDS), 
            "figqa": ("FigQA", FIGQA_FIXED_IDS)
        }
        
        self.split, self.selected_ids = split_mapping[split.lower()]
        self.dataset = None
        
    def load_problems(self) -> Dict[str, Dict[str, Any]]:
        """Load Lab-Bench dataset problems with fixed ID sampling."""
        if self.dataset is None:
            # Load the full split
            full_dataset = datasets.load_dataset("futurehouse/lab-bench", self.split, split="train")
            
            # Filter to pre-selected IDs
            filtered_data = []
            selected_id_set = set(self.selected_ids)
            for example in full_dataset:
                if example["id"] in selected_id_set:
                    filtered_data.append(example)
                    
            self.dataset = filtered_data
        
        problems = {}
        for idx, example in enumerate(self.dataset):
            # Create multiple choice format: ideal + distractors
            choices = [example["ideal"]] + example["distractors"]
            
            # Shuffle choices but keep track of correct index
            choice_pairs = list(enumerate(choices))
            random.seed(hash(example["id"]))  # Deterministic shuffle per question
            random.shuffle(choice_pairs)
            random.seed()
            
            shuffled_choices = [choice for _, choice in choice_pairs]
            correct_index = next(i for i, (orig_idx, _) in enumerate(choice_pairs) if orig_idx == 0)
            
            problem_id = f"labbench_{self.split.lower()}_{idx}"
            problem_data = {
                "question": example["question"],
                "choices": shuffled_choices,
                "correct_index": correct_index,
                "correct_answer": example["ideal"],
                "original_id": example["id"],
                "subtask": example["subtask"],
                "split": self.split,
                "canary": example["canary"],
            }
            
            # Add split-specific fields
            if self.split == "FigQA":
                problem_data["figure"] = example.get("figure")
                problem_data["figure_path"] = example.get("figure-path")
                problem_data["sources"] = example.get("source", [])
                if type(problem_data["sources"]) is str:
                    problem_data["sources"] = [problem_data["sources"]]
            elif self.split == "LitQA2":
                problem_data["sources"] = example.get("sources", [])
                problem_data["is_opensource"] = example.get("is_opensource")
                problem_data["key_passage"] = example.get("key-passage", "")
            
            problems[problem_id] = problem_data
        
        return problems
    
    def evaluate(self, problem_id: str, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate multiple choice Lab-Bench question.
        
        Args:
            problem_id: Problem identifier
            input_dict: Should contain either "answer" (str) or "answer_index" (int)
            
        Returns:
            Evaluation results with accuracy score
        """
        problem = self.get_problem(problem_id)
        if not problem:
            return {
                "score": 0.0,
                "passed": False,
                "details": {},
                "error": f"Problem {problem_id} not found"
            }
        
        # Handle both text answer and index answer
        predicted_answer = input_dict.get("answer", "").strip()
        predicted_index = input_dict.get("answer_index")
        
        ground_truth_index = problem["correct_index"]
        ground_truth_answer = problem["correct_answer"].strip()
        choices = problem["choices"]
        
        # Determine if answer is correct
        correct = False
        
        if predicted_index is not None:
            # If index provided, check if it matches
            correct = predicted_index == ground_truth_index
            predicted_answer = choices[predicted_index] if 0 <= predicted_index < len(choices) else "Invalid index"
        elif predicted_answer:
            # If text answer provided, check exact match with correct answer or any choice
            correct = (predicted_answer.lower() == ground_truth_answer.lower() or
                      predicted_answer.lower() in [choice.lower() for choice in choices])
            
            # Find the index if it matches a choice
            if correct:
                for i, choice in enumerate(choices):
                    if predicted_answer.lower() == choice.lower():
                        predicted_index = i
                        break
        
        score = 1.0 if correct else 0.0
        
        return {
            "score": score,
            "passed": correct,
            "details": {
                "predicted_answer": predicted_answer,
                "predicted_index": predicted_index,
                "ground_truth_answer": ground_truth_answer,
                "ground_truth_index": ground_truth_index,
                "choices": choices,
                "question": problem["question"],
                "split": problem["split"],
                "subtask": problem["subtask"],
                "original_id": problem["original_id"],
                "exact_match": correct
            },
            "error": None
        }
    
    def get_selected_ids(self) -> List[str]:
        """Return the list of selected original IDs for reproducibility."""
        return self.selected_ids
    
    def get_input_format(self) -> Dict[str, str]:
        """Return expected input format for Lab-Bench."""
        return {
            "answer": "str - The predicted answer text (optional if answer_index provided)",
            "answer_index": "int - The index of the chosen answer in the choices list (optional if answer provided)"
        }
    
    def get_output_format(self) -> Dict[str, str]:
        """Return evaluation output format for Lab-Bench."""
        return {
            "score": "float - Accuracy (0.0 or 1.0)",
            "passed": "bool - Whether the answer is correct",
            "details": "dict - Contains predicted/ground truth answers, choices, question info, metadata",
            "error": "str - Error message if evaluation failed"
        }
    
    def get_problem_statement(self, problem_data: Dict[str, Any]) -> str:
        """
        Generate a problem statement for a problem based on the benchmark's split type.
        
        Args:
            problem_data: Dictionary containing the problem information
            
        Returns:
            str: Formatted problem statement with instructions specific to the split type
        """
        return create_problem_statement(problem_data)