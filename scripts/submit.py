#!/usr/bin/env python3
"""
Kaggle Competition Submission Script
Validates and submits predictions to March Machine Learning Mania 2026
"""

import argparse
import sys
import subprocess
from pathlib import Path
import pandas as pd


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Submit predictions to Kaggle competition with validation'
    )
    parser.add_argument(
        "-e", "--experiment",
        type=str,
        help='Name of the experiment (used to locate submission file)'
    )
    parser.add_argument(
        "-s", "--submission_type",
        type=str,
        choices=['blend', 'model_all', 'stacked'],
        help='Type of submission (blend, model_all, or stacked)'
    )
    
    return parser.parse_args()


def validate_paths(experiment_name, submission_type):
    """Validate that required files exist."""
    # Construct submission file path
    submission_path = Path(f'experiments/{experiment_name}/data/inference/{submission_type}_submission.csv')
    
    # Sample submission path
    sample_path = Path('data/march-machine-learning-mania-2026/SampleSubmissionStage2.csv')
    
    # Check if submission file exists
    if not submission_path.exists():
        print(f"Error: Submission file not found at {submission_path}")
        sys.exit(1)
    
    # Check if sample submission exists
    if not sample_path.exists():
        print(f"Error: Sample submission file not found at {sample_path}")
        sys.exit(1)
    
    return submission_path, sample_path


def validate_submission_ids(submission_path, sample_path):
    """Validate that all IDs in sample submission are present in the submission file."""
    print("Loading submission files...")
    
    try:
        # Load both files
        submission_df = pd.read_csv(submission_path)
        sample_df = pd.read_csv(sample_path)
        
        if submission_df.empty:
            print(f"Error: Submission file {submission_path} is empty.")
            sys.exit(1)
            
        if (submission_df.shape[0]) != (sample_df.shape[0]):
            print(f"Warning: Submission file has {submission_df.shape[0]} rows, but sample submission has {sample_df.shape[0]} rows.")
            sys.exit(1)
        
        if (submission_df.columns != sample_df.columns).any():
            print(f"Warning: Submission columns {submission_df.columns.tolist()} do not match sample submission columns {sample_df.columns.tolist()}.")
            sys.exit(1)
            
        print(f"Sample submission has {len(sample_df)} rows")
        print(f"Your submission has {len(submission_df)} rows")
        
        # Get ID column (assuming first column or 'ID' column)
        if 'ID' in sample_df.columns:
            sample_ids = set(sample_df['ID'])
            submission_ids = set(submission_df['ID'])
        else:
            # Use first column as ID
            sample_ids = set(sample_df.iloc[:, 0])
            submission_ids = set(submission_df.iloc[:, 0])
        
        # Check if all sample IDs are present in submission
        missing_ids = sample_ids - submission_ids
        
        if missing_ids:
            print(f"\nError: {len(missing_ids)} IDs from sample submission are missing in your submission:")
            print(f"First 10 missing IDs: {list(missing_ids)[:10]}")
            sys.exit(1)
        
        print("\n✓ All required IDs are present in the submission")
        
        # Check for extra IDs (warning only)
        extra_ids = submission_ids - sample_ids
        if extra_ids:
            print(f"Warning: {len(extra_ids)} extra IDs found in submission (not in sample)")
        
        return True
        
    except Exception as e:
        print(f"Error validating submission: {e}")
        sys.exit(1)


def submit_to_kaggle(submission_path, submission_type):
    """Submit the file to Kaggle competition."""
    competition_name = "march-machine-learning-mania-2026"
    message = f"{submission_type} - Submission via API"
    
    print(f"\nSubmitting to Kaggle competition: {competition_name}")
    print(f"File: {submission_path}")
    print(f"Message: {message}")
    
    # Construct kaggle command
    cmd = [
        'kaggle',
        'competitions',
        'submit',
        '-c', competition_name,
        '-f', str(submission_path),
        '-m', message
    ]
    
    try:
        # Execute the command
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        
        print("\n" + "="*50)
        print("SUBMISSION SUCCESSFUL!")
        print("="*50)
        print(result.stdout)
        
        return True
        
    except subprocess.CalledProcessError as e:
        print("\n" + "="*50)
        print("SUBMISSION FAILED!")
        print("="*50)
        print(f"Error: {e.stderr}")
        sys.exit(1)
    except FileNotFoundError:
        print("\nError: 'kaggle' command not found. Please install kaggle CLI:")
        print("  pip install kaggle")
        sys.exit(1)


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_arguments()
    
    print("="*50)
    print("Kaggle Submission Script")
    print("="*50)
    print(f"Experiment: {args.experiment}")
    print(f"Submission Type: {args.submission_type}")
    print("="*50 + "\n")
    
    # Validate paths
    submission_path, sample_path = validate_paths(args.experiment, args.submission_type)
    
    # Validate IDs
    validate_submission_ids(submission_path, sample_path)
    
    # Submit to Kaggle
    submit_to_kaggle(submission_path, args.submission_type)
    
    print("\nDone!")


if __name__ == '__main__':
    main()