"""Predict marks using the saved model."""
import argparse
from src.modeling import load_model, predict_marks

def main():
    parser = argparse.ArgumentParser(description="Predict marks from study hours.")
    parser.add_argument("--hours", type=float, required=True, help="Study hours (0 to 24).")
    args = parser.parse_args()
    model = load_model()
    prediction = predict_marks(model, args.hours)
    print(f"Estimated marks for {args.hours:g} study hours: {prediction:.2f}/100")
    print("Note: This is a model estimate, not a guaranteed result.")

if __name__ == "__main__":
    main()
