import os
import glob
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from scipy.stats import wasserstein_distance
from pydantic import BaseModel

class EvaluationConfig(BaseModel):
    """
    Configuration for the evaluation process.
    """
    type: str = "cellprofiler"
    compare_dir: str
    ground_truth_dir: str
    components: Optional[List[str]] = None
    threshold: float = 0.75  # default threshold to avoid attribute errors
    
def get_evaluator(evaluation_config: EvaluationConfig) -> Any:
    """
    Returns an evaluator based on the provided configuration.

    Args:
        evaluation_config (dict): Configuration dictionary for the evaluator.
    """
    if evaluation_config.type == "cellprofiler":
        return get_evaluator_cellprofiler(evaluation_config)
    else:
        raise ValueError(f"Unknown evaluation type: {evaluation_config.type}")

def get_evaluator_cellprofiler(evaluation_config):
    """
    Returns an evaluator based on the providedf configuration.

    Args:
        evaluation_config (dict): Configuration dictionary for the evaluator.

    Returns:
        Evaluator: An instance of the evaluator class specified in the configuration.
    """
    compare_dir = evaluation_config.compare_dir
    ground_truth_dir = evaluation_config.ground_truth_dir

    # Fall back to a non-existent path to avoid accidental discovery, and avoid raising
    compare_dir_path = Path(compare_dir) if compare_dir else Path("__nonexistent__")
    ground_truth_dir_path = Path(ground_truth_dir) if ground_truth_dir else Path("__nonexistent__")

    # Auto-detect components from available CSV files if not provided in config.
    # Do not raise on missing dirs/files; just fall back to an empty component list.
    def _infer_component_from_filename(p: Path) -> str:
        stem = p.stem
        parts = stem.split("_")
        cand = parts[-1] if parts else stem
        return cand[:1].upper() + cand[1:] if cand else cand

    components_cfg = evaluation_config.components
    if components_cfg:
        components: List[str] = list(components_cfg)
    else:
        known = ["Cells", "Cytoplasm", "Nuclei", "Nucleoli"]
        detected_known = [
            c for c in known
            if list(compare_dir_path.glob(f"*{c}*.csv")) and list(ground_truth_dir_path.glob(f"*{c}*.csv"))
        ]

        if detected_known:
            components = detected_known
        else:
            # Only attempt inference if both dirs exist; otherwise leave empty.
            if compare_dir_path.exists() and ground_truth_dir_path.exists():
                cmp_comps = {_infer_component_from_filename(p) for p in compare_dir_path.glob("*.csv")}
                gt_comps = {_infer_component_from_filename(p) for p in ground_truth_dir_path.glob("*.csv")}
                components = sorted(cmp_comps & gt_comps)
            else:
                components = []

    threshold: float = float(getattr(evaluation_config, "threshold", 0.75))

    return CellProfilerEvaluator(compare_dir_path, ground_truth_dir_path, components, threshold)





def mmd_distance(X, Y, kernel='rbf', gamma=1.0):
    """
    Calculate Maximum Mean Discrepancy between two distributions
    X, Y: arrays of shape (n_samples, n_features)
    """
    m, n = X.shape[0], Y.shape[0]
    
    # Calculate kernel matrices
    XX = rbf_kernel(X, X, gamma=gamma)
    YY = rbf_kernel(Y, Y, gamma=gamma)
    XY = rbf_kernel(X, Y, gamma=gamma)
    
    # Calculate MMD^2
    mmd_squared = (np.sum(XX) / (m * m) + 
                   np.sum(YY) / (n * n) - 
                   2 * np.sum(XY) / (m * n))
    
    return np.sqrt(max(0, mmd_squared))


class CellProfilerEvaluator:
    def __init__(self, cmp_dir: Path, gt_dir: Path, comps: List[str], thresh: float) -> None:
        self.compare_dir = cmp_dir
        self.gt_dir = gt_dir
        self.components = comps
        self.threshold = thresh

    def load_component_data(self, folder_path, component_name):
        """Load data for a specific cell component from a folder."""
        # change to any file name that contains the component_name 
        # make this more robust by using glob
        if os.path.exists(folder_path):
            # all_files down to bottom layer, if there is a subfolder, look into it
            all_files = glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True)
            # match any CSV whose filename contains the component name (case-insensitive)
            matches = [f for f in all_files if component_name.lower() in os.path.basename(f).lower()]
            # choose one deterministically (prefer the shortest filename = more specific)
            file_path = sorted(matches, key=lambda f: len(os.path.basename(f)))[0] if matches else None
            if file_path and os.path.exists(file_path):
                return pd.read_csv(file_path)
            else:
                # Avoid printing "None not found"
                # print(f"Warning: No CSV found for component '{component_name}' in {folder_path}")
                return None
        
    def calculate_emd_similarity(self, features1, features2):
        """Calculate Earth Mover Distance similarity between two feature sets."""
        similarities = {}
        
        # Get common features
        common_features = set(features1.columns) & set(features2.columns)
        
        for feature in common_features:
            try:
                # Extract feature values
                values1 = features1[feature].dropna().values
                values2 = features2[feature].dropna().values
                
                # first normalize the values
                min_val = min(np.min(values1), np.min(values2))
                max_val = max(np.max(values1), np.max(values2))
                
                if min_val == max_val:
                    # If all values are the same, similarity is 1
                    # similarities[feature] = 1.0
                    continue
                
                values1 = (values1 - min_val) / (max_val - min_val)  
                values2 = (values2 - min_val) / (max_val - min_val)
                
                # check if nan
                if np.isnan(values1).any() or np.isnan(values2).any():
                    continue

                if len(values1) > 0 and len(values2) > 0:
                    distance = wasserstein_distance(values1, values2)
                    similarity = np.exp(-distance)
                    similarities[feature] = similarity
                else:
                    similarities[feature] = 0.0
                    
            except Exception:
                continue

        return similarities
    
    def extract_features_by_image(self, df, image_col='ImageNumber'):
        """Extract numerical features grouped by image number."""
        if df is None or df.empty:
            return {}
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if image_col in numerical_cols:
            numerical_cols.remove(image_col)
        
        features_by_image = {}
        for image_num in df[image_col].unique():
            image_data = df[df[image_col] == image_num]
            features_by_image[str(image_num)] = image_data[numerical_cols]

        return features_by_image
    

    def _evaluate_component(self, component: str) -> Optional[Dict[str, Any]]:
        bad_quality_data = self.load_component_data(str(self.compare_dir), component)
        ground_truth_data = self.load_component_data(str(self.gt_dir), component)
        if bad_quality_data is None or ground_truth_data is None:
            return {"overall_similarity": 0.0, "feature_similarities": {}, "image_similarities": {}, "num_images": 0, "num_features": 0, "skipped": f"Data not found for component {component}"}

        bad_quality_by_image = self.extract_features_by_image(bad_quality_data)
        ground_truth_by_image = self.extract_features_by_image(ground_truth_data)

        common_images = set(bad_quality_by_image.keys()) & set(ground_truth_by_image.keys())
        if not common_images:
            return {
                "overall_similarity": 0.0,
                "feature_similarities": {},
                "image_similarities": {},
                "num_images": 0,
                "num_features": 0,
                "skipped": f"No common images for {component}",
            }

        image_similarities: Dict[int, Dict[str, float]] = {}
        image_overall_scores: Dict[int, float] = {}

        for image_num in common_images:
            bad_features = bad_quality_by_image[image_num]
            gt_features = ground_truth_by_image[image_num]
            sims = self.calculate_emd_similarity(bad_features, gt_features)
            image_similarities[image_num] = sims
            image_overall_scores[image_num] = np.mean(list(sims.values())) if sims else 0.0

        all_features = set()
        for s in image_similarities.values():
            all_features.update(s.keys())

        avg_feature_sims: Dict[str, float] = {}
        for feat in all_features:
            vals = [sims.get(feat, 0.0) for sims in image_similarities.values()]
            avg_feature_sims[feat] = float(np.mean(vals)) if len(vals) > 0 else 0.0
            

        overall_similarity = float(np.mean(list(avg_feature_sims.values()))) if len(avg_feature_sims) > 0 else 0.0

        return {
            "overall_similarity": overall_similarity,
            "feature_similarities": avg_feature_sims,
            "image_similarities": image_overall_scores,
            "num_images": len(common_images),
            "num_features": len(avg_feature_sims),
        }

    def evaluate(self) -> Dict[str, Any]:
        component_results: Dict[str, Dict[str, Any]] = {}
        
        if not self.compare_dir.exists():
            return {
                "passed": False,
                "global_similarity": 0.0,
                "threshold": self.threshold,
                "components": component_results,
                "compare_dir": str(self.compare_dir),
                "ground_truth_dir": str(self.gt_dir),
                "skipped": f"Compare directory '{self.compare_dir}' does not exist",
            }
        # check available components inside the ground truth directory
        
        if self.gt_dir.exists():
            components = [p.stem for p in self.gt_dir.glob("*.csv") if p.is_file()]
            for comp in components:
                if comp not in self.components:
                    self.components.append(comp)
        
        # Evaluate each component
        failed_components = []

        for comp in self.components:
            res = self._evaluate_component(comp)
            if res is not None:
                component_results[comp] = res
            if "skipped" in res:
                failed_components.append(comp)

        overall_scores = [d["overall_similarity"] for d in component_results.values()]
        global_similarity = float(np.mean(overall_scores)) if overall_scores else 0.0
        passed = bool(global_similarity >= self.threshold)

        if len(failed_components) > 0:
            return {
                "passed": passed,
                "global_similarity": global_similarity,
                "threshold": self.threshold,
                "components": component_results,
                "compare_dir": str(self.compare_dir),
                "ground_truth_dir": str(self.gt_dir),
                "skipped": f"Failed evaluation for these components as no measurements could be found at {self.compare_dir}: {', '.join(failed_components)}",
            }
        
        
        return {
            "passed": passed,
            "global_similarity": global_similarity,
            "threshold": self.threshold,
            "components": component_results,
            "compare_dir": str(self.compare_dir),
            "ground_truth_dir": str(self.gt_dir),
        }

    # Optional convenience
    def __call__(self) -> Dict[str, Any]:
        return self.evaluate()


# if __name__ == "__main__":
#     import sys
#     import json
#     import pathlib

#     compare_dir = pathlib.Path("/Users/machang/Documents/research-work/CellMMAgent/CellDev/measurements")
#     ground_truth_dir = pathlib.Path("/Users/machang/Documents/research-work/CellMMAgent/metrics/ground_truth")

#     evaluator = CellProfilerEvaluator(compare_dir, ground_truth_dir, comps=["Cells", "Cytoplasm", "Nuclei", "Nucleoli"], thresh=0.75)
#     results = evaluator.evaluate()
    
#     # print component results
#     print(f"Evaluation results for components in {compare_dir} against {ground_truth_dir}:")
#     for comp, res in results["components"].items():
#         print(f"\nComponent: {comp}")
#         print(f"Overall Similarity: {res['overall_similarity']:.4f}")
#         print(f"Number of Images: {res['num_images']}, Number of Features: {res['num_features']}")
    
#     # list all features that is lower than threshold
#     low_features = []
#     for comp, res in results["components"].items():
#         for feat, sim in res["feature_similarities"].items():
#             if sim < results["threshold"]:
#                 low_features.append(f"{comp}.{feat}: {sim:.4f}")
                    
#     if low_features:
#         print("\nFeatures below threshold:")
#         for lf in low_features:
#             print(lf)
#     else:
#         print("\nAll features are above the threshold.")