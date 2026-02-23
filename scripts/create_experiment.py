import os

PROJECT_STRUCTURE = [
    "logs",
    "data/bronze", "data/silver", "data/gold",
    "models",
]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("-e", "--experiment", type=str, required=True, help="Experiment name or ID")

    args = parser.parse_args()

    #folder
    experiment_path: str = os.path.join(
        'experiments', 
        args.experiment 
    )
    if not os.path.isdir(experiment_path):
        os.makedirs(experiment_path)

    for experiment_subfolder in PROJECT_STRUCTURE:
        subfolder_path: str = os.path.join(
            experiment_path,
            experiment_subfolder
        )
        if not os.path.isdir(subfolder_path):
            os.makedirs(subfolder_path)