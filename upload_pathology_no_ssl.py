#!/usr/bin/env python3
"""
Script to upload Pathology-Dataset to Hugging Face Hub with SSL verification disabled
"""

import os
import ssl
from pathlib import Path
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError
import argparse

# Disable SSL verification
ssl._create_default_https_context = ssl._create_unverified_context
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''


def upload_pathology_dataset(
    dataset_path: str = "/Users/machang/Documents/research-work/CellMMAgent/Pathology-Dataset",
    repo_name: str = "changma/Pathology-Dataset",
    token: str = None
):
    """
    Upload Pathology dataset to Hugging Face Hub

    Args:
        dataset_path: Local path to the Pathology-Dataset folder
        repo_name: Name of the repository on Hugging Face Hub
        token: Hugging Face token (if None, will try to get from environment or cache)
    """

    # Initialize Hugging Face API
    api = HfApi()

    # Verify dataset path exists
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    print(f"Found dataset at: {dataset_path}")
    print(f"Repository name: {repo_name}")

    try:
        # Try to create the repository (will fail if it already exists)
        create_repo(
            repo_id=repo_name,
            repo_type="dataset",
            private=False,
        )
        print(f"Created new dataset repository: {repo_name}")
    except Exception as e:
        if "already exists" in str(e).lower() or "409" in str(e) or "conflict" in str(e).lower():
            print(f"Repository {repo_name} already exists, will update it")
        else:
            print(f"Error creating repository: {e}")
            raise

    # Upload the dataset files
    print("Starting upload of dataset files...")

    try:
        # Use upload_large_folder for better handling of large datasets
        api.upload_large_folder(
            folder_path=str(dataset_path),
            repo_id=repo_name,
            repo_type="dataset",
            ignore_patterns=[
                ".git",
                ".gitignore",
                "__pycache__",
                "*.pyc",
                ".DS_Store",
                "metastasis_staging/patient_*/**",
                "metastasis_staging\\patient_*\\**"
            ]
        )
        print("Successfully uploaded dataset to Hugging Face Hub!")
        print(f"Dataset available at: https://huggingface.co/datasets/{repo_name}")

    except Exception as e:
        print(f"Error uploading dataset: {e}")
        print("If the upload is still failing due to size, consider:")
        print("   - Splitting the dataset into smaller batches")
        print("   - Using Git LFS for large files")
        print("   - Compressing large files before upload")
        raise


def main():
    parser = argparse.ArgumentParser(description="Upload Pathology dataset to Hugging Face Hub")
    parser.add_argument(
        "--dataset-path",
        default="/Users/machang/Documents/research-work/CellMMAgent/Pathology-Dataset",
        help="Path to the Pathology-Dataset folder"
    )
    parser.add_argument(
        "--repo-name",
        default="changma/Pathology-Dataset",
        help="Repository name on Hugging Face Hub"
    )
    parser.add_argument(
        "--token",
        help="Hugging Face token (optional if already logged in)"
    )

    args = parser.parse_args()

    # Check if user is logged in to Hugging Face
    try:
        api = HfApi(token=args.token)
        user_info = api.whoami()
        print(f"Logged in as: {user_info['name']}")
    except Exception as e:
        print("Not logged in to Hugging Face Hub.")
        print("Please run 'huggingface-hub login' or provide a token with --token")
        print("You can get a token from: https://huggingface.co/settings/tokens")
        return 1

    try:
        upload_pathology_dataset(
            dataset_path=args.dataset_path,
            repo_name=args.repo_name,
            token=args.token
        )
        return 0
    except Exception as e:
        print(f"Upload failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
