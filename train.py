"""Train and evaluate the study-hours/marks regression model."""
import argparse
from src.config import DEFAULT_DATA_PATH
from src.modeling import train_model

def main():
    parser = argparse.ArgumentParser(description="Train a Linear Regression model.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to CSV containing HOURS and MARKS.")
    args = parser.parse_args()
    _, metrics = train_model(data_path=args.data)
    print("Training and holdout evaluation completed.")
    for key, value in metrics.items():
        print(f"{key}: {value}")

if __name__ == "__main__":
    main()
