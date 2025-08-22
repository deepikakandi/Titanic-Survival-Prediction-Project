import pandas as pd
import joblib
import json
import argparse


def load_pipeline(path='models/titanic_pipeline.joblib'):
    """
    Load the saved preprocessing + model pipeline from disk.

    Parameters
    ----------
    path : str
        Path to the joblib file containing the trained pipeline.

    Returns
    -------
    sklearn.pipeline.Pipeline
        The loaded pipeline.
    """
    return joblib.load(path)


def load_threshold(path='models/threshold.json'):
    """
    Load the default decision threshold from disk.

    Parameters
    ----------
    path : str
        Path to the JSON file containing threshold information.

    Returns
    -------
    float
        The default threshold to use for classification decisions.
    """
    try:
        with open(path) as f:
            data = json.load(f)
        return data.get('best_f1_threshold', 0.5)
    except FileNotFoundError:
        return 0.5


def main():
    parser = argparse.ArgumentParser(description='Score Titanic passengers for survival prediction.')
    parser.add_argument('--in_csv', required=True, help='Input CSV file with passenger data.')
    parser.add_argument('--out_csv', required=True, help='Output CSV file to save predictions.')
    parser.add_argument('--threshold', type=float, default=None, help='Optional custom decision threshold. If not provided, uses the saved best F1 threshold.')
    parser.add_argument('--model_path', default='models/titanic_pipeline.joblib', help='Path to the saved pipeline.')
    parser.add_argument('--threshold_path', default='models/threshold.json', help='Path to the saved threshold JSON.')
    args = parser.parse_args()

    # Load data
    df = pd.read_csv(args.in_csv)

    # Load pipeline and predict probabilities
    pipeline = load_pipeline(args.model_path)
    proba = pipeline.predict_proba(df)[:, 1]

    # Determine threshold
    if args.threshold is not None:
        thr = args.threshold
    else:
        thr = load_threshold(args.threshold_path)

    # Classification
    pred = (proba >= thr).astype(int)

    # Save results
    df_out = df.copy()
    df_out['survive_proba'] = proba
    df_out['survive_pred'] = pred
    df_out.to_csv(args.out_csv, index=False)
    print(f'Predictions saved to {args.out_csv} using threshold {thr:.3f}')


if __name__ == '__main__':
    main()