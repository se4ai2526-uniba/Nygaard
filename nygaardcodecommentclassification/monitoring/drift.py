"""Drift detection module using DeepChecks.

This module provides functionality for:
1. Loading real dataset samples
2. Generating synthetic drifted data by modifying labels (multilabel problem)
3. Running drift detection using DeepChecks NLP suite

The drift simulation creates realistic scenarios by taking real comments
from the training set and assigning different/random labels to them,
simulating concept drift in a multilabel classification context.
"""

import logging
from pathlib import Path
import random
from typing import Literal

from deepchecks.nlp import TextData
from deepchecks.nlp.checks import LabelDrift, PropertyDrift
import numpy as np
import pandas as pd

from nygaardcodecommentclassification import config

logger = logging.getLogger(__name__)

MONITORING_DATA_DIR = Path("data/monitoring")
INTERIM_DATA_DIR = config.INTERIM_DATA_DIR
REPORTS_DIR = Path("reports/monitoring")


def load_training_data(language: str) -> pd.DataFrame:
    """Load the real training dataset for a given language.

    Args:
        language: One of 'java', 'python', 'pharo'.

    Returns:
        DataFrame with 'combo' (text) and 'labels' (multilabel array) columns.

    Raises:
        FileNotFoundError: If the training data file doesn't exist.
        ValueError: If the language is not supported.
    """
    if language not in config.LANGUAGES:
        raise ValueError(f"Unsupported language: {language}. Must be one of {config.LANGUAGES}")

    train_path = INTERIM_DATA_DIR / f"{language}_train-cleaned-00000-of-00001.parquet"

    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_path}")

    df = pd.read_parquet(train_path)
    logger.info(f"Loaded {len(df)} training samples for {language}")
    return df


def log_prediction(text: str, language: str, prediction: list) -> None:
    """Append a prediction record to monitoring CSV.

    Args:
        text: The input text (combo) that was classified.
        language: The programming language.
        prediction: The predicted labels as a list.
    """
    MONITORING_DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = MONITORING_DATA_DIR / f"{language}_current.csv"

    df = pd.DataFrame([{"combo": text, "labels": str(prediction)}])
    header = not file_path.exists()
    df.to_csv(file_path, mode="a", header=header, index=False)


def simulate_drift_data(
    language: str,
    n_samples: int = 100,
    drift_mode: Literal["label_swap", "label_skew", "random_labels"] = "label_swap",
    drift_intensity: float = 0.8,
) -> Path:
    """Generate synthetic drifted data by modifying labels of real samples.

    This function takes real comments from the training dataset and assigns
    different labels to simulate concept drift in a multilabel classification
    context.

    Args:
        language: One of 'java', 'python', 'pharo'.
        n_samples: Number of samples to generate.
        drift_mode: Type of drift to simulate:
            - 'label_swap': Swap labels between classes (e.g., 'summary' <-> 'usage')
            - 'label_skew': Heavily skew towards one or two labels
            - 'random_labels': Completely random label assignment
        drift_intensity: Proportion of samples to apply drift to (0.0 to 1.0).

    Returns:
        Path to the generated CSV file.

    Raises:
        FileNotFoundError: If training data doesn't exist.
        ValueError: If language is not supported.
    """
    MONITORING_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load real training data
    train_df = load_training_data(language)
    labels_list = config.LABELS[language]
    n_labels = len(labels_list)

    # Sample real comments (with replacement if n_samples > dataset size)
    if n_samples > len(train_df):
        sampled_df = train_df.sample(n=n_samples, replace=True, random_state=config.SEED)
    else:
        sampled_df = train_df.sample(n=n_samples, replace=False, random_state=config.SEED)

    sampled_df = sampled_df.reset_index(drop=True)
    combos = sampled_df["combo"].tolist()

    # Get original labels as numpy arrays
    original_labels = []
    for lbl in sampled_df["labels"]:
        if isinstance(lbl, np.ndarray):
            original_labels.append(lbl)
        elif isinstance(lbl, list):
            original_labels.append(np.array(lbl))
        else:
            # Try to parse from string
            try:
                import ast

                parsed = ast.literal_eval(str(lbl))
                original_labels.append(np.array(parsed))
            except (ValueError, SyntaxError):
                original_labels.append(np.zeros(n_labels, dtype=int))

    original_labels = np.array(original_labels)

    # Apply drift based on mode
    drifted_labels = original_labels.copy()
    n_drift = int(n_samples * drift_intensity)
    drift_indices = random.sample(range(n_samples), n_drift)

    if drift_mode == "label_swap":
        # Swap labels: rotate the label vector by a random amount
        for idx in drift_indices:
            shift = random.randint(1, n_labels - 1)
            drifted_labels[idx] = np.roll(original_labels[idx], shift)
            # Ensure at least one label is active
            if drifted_labels[idx].sum() == 0:
                drifted_labels[idx][random.randint(0, n_labels - 1)] = 1

    elif drift_mode == "label_skew":
        # Heavily skew towards one or two dominant labels
        dominant_labels = random.sample(range(n_labels), min(2, n_labels))
        for idx in drift_indices:
            new_label = np.zeros(n_labels, dtype=int)
            for dom_lbl in dominant_labels:
                if random.random() < 0.9:  # 90% chance for dominant label
                    new_label[dom_lbl] = 1
            # Ensure at least one label is active
            if new_label.sum() == 0:
                new_label[dominant_labels[0]] = 1
            drifted_labels[idx] = new_label

    elif drift_mode == "random_labels":
        # Completely random multilabel assignment
        for idx in drift_indices:
            new_label = np.zeros(n_labels, dtype=int)
            # Random number of active labels (1 to n_labels)
            n_active = random.randint(1, max(2, n_labels // 2))
            active_indices = random.sample(range(n_labels), n_active)
            for active_idx in active_indices:
                new_label[active_idx] = 1
            drifted_labels[idx] = new_label

    # Create DataFrame with drifted data
    drifted_df = pd.DataFrame(
        {"combo": combos, "labels": [lbl.tolist() for lbl in drifted_labels]}
    )

    # Save to monitoring directory
    output_path = MONITORING_DATA_DIR / f"{language}_current.csv"
    drifted_df.to_csv(output_path, index=False)

    logger.info(
        f"Generated {n_samples} drifted samples for {language} "
        f"(mode={drift_mode}, intensity={drift_intensity})"
    )

    return output_path


def _convert_multilabel_to_class_indices(labels_array: np.ndarray) -> list[list[int]]:
    """Convert multilabel binary array to list of active class indices.

    Args:
        labels_array: 2D numpy array of shape (n_samples, n_classes) with binary values.

    Returns:
        List of lists, where each inner list contains indices of active classes.
    """
    result = []
    for row in labels_array:
        indices = np.where(row == 1)[0].tolist()
        if not indices:
            indices = [0]  # Default to first class if no label is active
        result.append(indices)
    return result


def run_drift_check(language: str) -> dict:
    """Run drift detection comparing training data with current monitoring data.

    Uses DeepChecks NLP suite to detect:
    - Label drift: Changes in label distribution
    - Property drift: Changes in text properties (length, etc.)

    Args:
        language: One of 'java', 'python', 'pharo'.

    Returns:
        Dictionary containing:
            - 'has_drift': Boolean indicating if drift was detected
            - 'label_drift_score': Score for label distribution drift
            - 'report_path': Path to the HTML report
            - 'details': Detailed drift information

    Raises:
        FileNotFoundError: If training or monitoring data doesn't exist.
        ValueError: If language is not supported.
    """
    if language not in config.LANGUAGES:
        raise ValueError(f"Unsupported language: {language}. Must be one of {config.LANGUAGES}")

    # Load training (reference) data
    train_df = load_training_data(language)

    # Load current monitoring data
    current_path = MONITORING_DATA_DIR / f"{language}_current.csv"
    if not current_path.exists():
        raise FileNotFoundError(
            f"No monitoring data found for {language}. "
            "Run simulate_drift_data() or collect predictions first."
        )

    current_df = pd.read_csv(current_path)
    logger.info(f"Loaded {len(current_df)} current samples for {language}")

    # Parse labels from current data (may be stored as strings)
    current_labels = []
    n_labels = len(config.LABELS[language])
    for lbl in current_df["labels"]:
        if isinstance(lbl, str):
            try:
                import ast

                parsed = ast.literal_eval(lbl)
                current_labels.append(np.array(parsed))
            except (ValueError, SyntaxError):
                current_labels.append(np.zeros(n_labels, dtype=int))
        elif isinstance(lbl, (list, np.ndarray)):
            current_labels.append(np.array(lbl))
        else:
            current_labels.append(np.zeros(n_labels, dtype=int))

    current_labels = np.array(current_labels)

    # Process training labels
    train_labels = []
    for lbl in train_df["labels"]:
        if isinstance(lbl, np.ndarray):
            train_labels.append(lbl)
        elif isinstance(lbl, list):
            train_labels.append(np.array(lbl))
        else:
            try:
                import ast

                parsed = ast.literal_eval(str(lbl))
                train_labels.append(np.array(parsed))
            except (ValueError, SyntaxError):
                train_labels.append(np.zeros(n_labels, dtype=int))

    train_labels = np.array(train_labels)

    # Provide multilabel binary lists (Sequence[Sequence[0/1]]) as expected by DeepChecks
    # Ensure shapes align (pad/truncate if necessary)
    def _ensure_shape(arr: np.ndarray, expected_cols: int) -> np.ndarray:
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        # pad with zeros or truncate to expected_cols
        cols = arr.shape[1]
        if cols < expected_cols:
            pad = np.zeros((arr.shape[0], expected_cols - cols), dtype=int)
            arr = np.hstack([arr.astype(int), pad])
        elif cols > expected_cols:
            arr = arr[:, :expected_cols].astype(int)
        else:
            arr = arr.astype(int)
        return arr

    train_label_multi = _ensure_shape(train_labels, n_labels).tolist()
    current_label_multi = _ensure_shape(current_labels, n_labels).tolist()

    # Create TextData objects for DeepChecks
    train_text_data = TextData(
        raw_text=train_df["combo"].tolist(),
        label=train_label_multi,
        task_type="text_classification",
    )

    current_text_data = TextData(
        raw_text=current_df["combo"].tolist(),
        label=current_label_multi,
        task_type="text_classification",
    )

    # Run drift checks
    results = {"has_drift": False, "label_drift_score": 0.0, "details": {}}

    # 1. Label Drift Check
    try:
        label_drift_check = LabelDrift()
        label_drift_result = label_drift_check.run(
            train_dataset=train_text_data, test_dataset=current_text_data
        )

        # Extract drift score
        if hasattr(label_drift_result, "value") and label_drift_result.value is not None:
            drift_value = label_drift_result.value
            if isinstance(drift_value, dict):
                # Get the drift score from the result
                drift_score = drift_value.get("Drift score", 0.0)
            else:
                drift_score = float(drift_value) if drift_value else 0.0

            results["label_drift_score"] = drift_score
            results["details"]["label_drift"] = drift_value

            # Check if drift is significant (threshold: 0.1)
            if drift_score > 0.1:
                results["has_drift"] = True
                logger.warning(f"Label drift detected for {language}: score={drift_score}")

    except Exception as e:
        logger.error(f"Label drift check failed: {e}")
        results["details"]["label_drift_error"] = str(e)

    # 2. Property Drift Check (text properties)
    try:
        property_drift_check = PropertyDrift()
        property_drift_result = property_drift_check.run(
            train_dataset=train_text_data, test_dataset=current_text_data
        )

        if hasattr(property_drift_result, "value") and property_drift_result.value is not None:
            results["details"]["property_drift"] = property_drift_result.value

            # Check for significant property drift
            if isinstance(property_drift_result.value, dict):
                for prop, score in property_drift_result.value.items():
                    if isinstance(score, (int, float)) and score > 0.15:
                        results["has_drift"] = True
                        logger.warning(
                            f"Property drift detected in {prop} for {language}: score={score}"
                        )

    except Exception as e:
        logger.error(f"Property drift check failed: {e}")
        results["details"]["property_drift_error"] = str(e)

    # Generate HTML report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{language}_drift_report.html"

    try:
        # Create a combined report
        _generate_drift_report(language, results, report_path)
        results["report_path"] = str(report_path)
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")
        results["report_path"] = None

    # Log summary
    drift_status = "DETECTED" if results["has_drift"] else "NOT DETECTED"
    logger.info(f"Drift check for {language}: {drift_status}")

    return results


def _generate_drift_report(language: str, results: dict, output_path: Path) -> None:
    """Generate an HTML report summarizing drift detection results.

    Args:
        language: The programming language analyzed.
        results: Dictionary with drift detection results.
        output_path: Path where to save the HTML report.
    """
    labels_list = config.LABELS[language]

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Drift Report - {language.capitalize()}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 900px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .status {{ padding: 15px; border-radius: 5px; margin: 20px 0; font-size: 18px; font-weight: bold; }}
        .drift-detected {{ background-color: #ffebee; color: #c62828; border: 1px solid #ef9a9a; }}
        .no-drift {{ background-color: #e8f5e9; color: #2e7d32; border: 1px solid #a5d6a7; }}
        .metric {{ background-color: #f9f9f9; padding: 15px; margin: 10px 0; border-radius: 5px; border-left: 4px solid #2196F3; }}
        .metric-label {{ font-weight: bold; color: #333; }}
        .metric-value {{ font-size: 24px; color: #1976D2; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #f5f5f5; font-weight: bold; }}
        .label-list {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }}
        .label-tag {{ background-color: #e3f2fd; color: #1565c0; padding: 5px 12px; border-radius: 15px; font-size: 14px; }}
        .timestamp {{ color: #888; font-size: 12px; margin-top: 30px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 Drift Detection Report - {language.capitalize()}</h1>

        <div class="status {"drift-detected" if results["has_drift"] else "no-drift"}">
            {"⚠️ DRIFT DETECTED" if results["has_drift"] else "✅ NO SIGNIFICANT DRIFT DETECTED"}
        </div>

        <h2>📊 Label Drift Analysis</h2>
        <div class="metric">
            <div class="metric-label">Label Drift Score</div>
            <div class="metric-value">{results.get("label_drift_score", "N/A"):.4f}</div>
        </div>

        <h2>🏷️ Labels for {language.capitalize()}</h2>
        <div class="label-list">
            {"".join(f'<span class="label-tag">{label}</span>' for label in labels_list)}
        </div>

        <h2>📋 Detailed Results</h2>
        <table>
            <tr>
                <th>Check</th>
                <th>Result</th>
            </tr>
            <tr>
                <td>Label Distribution Drift</td>
                <td>{results.get("details", {}).get("label_drift", "N/A")}</td>
            </tr>
            <tr>
                <td>Text Property Drift</td>
                <td>{results.get("details", {}).get("property_drift", "N/A")}</td>
            </tr>
        </table>

        <p class="timestamp">Report generated at: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
    </div>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    logger.info(f"Drift report saved to: {output_path}")


def clear_monitoring_data(language: str) -> None:
    """Clear all monitoring data for a specific language.

    Args:
        language: The programming language to clear data for.
    """
    current_path = MONITORING_DATA_DIR / f"{language}_current.csv"
    embeddings_path = MONITORING_DATA_DIR / f"{language}_current_embeddings.npy"

    if current_path.exists():
        current_path.unlink()
        logger.info(f"Removed {current_path}")

    if embeddings_path.exists():
        embeddings_path.unlink()
        logger.info(f"Removed {embeddings_path}")
