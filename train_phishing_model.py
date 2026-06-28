import argparse
from phishing_detector import train_model


def main():
    parser = argparse.ArgumentParser(description='Train a phishing URL detection model.')
    parser.add_argument('--csv', required=True, help='Path to phishing dataset CSV file')
    parser.add_argument('--output', default='phishing_model.pkl', help='Output model file path')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set fraction')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed for reproducibility')
    args = parser.parse_args()

    model_path, metrics = train_model(
        csv_path=args.csv,
        model_path=args.output,
        test_size=args.test_size,
        random_state=args.random_state
    )

    print(f'Trained model saved to: {model_path}')
    print('Evaluation metrics:')
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  Test samples: {metrics['samples_tested']}")
    print(f"  Skipped invalid rows: {metrics['skipped_rows']}")


if __name__ == '__main__':
    main()
