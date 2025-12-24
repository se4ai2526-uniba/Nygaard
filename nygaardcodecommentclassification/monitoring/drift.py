"""Drift detection module using Alibi Detect and manual checks.

This module provides functionality for:
1. Loading real dataset samples
2. Generating synthetic drifted data by modifying labels (multilabel problem)
3. Running drift detection using Alibi Detect (Data Drift) and statistical checks (Label Drift)

The drift simulation creates realistic scenarios by taking real comments
from the training set and assigning different/random labels to them,
simulating concept drift in a multilabel classification context.
"""

import logging
from pathlib import Path
import random
from typing import List, Optional

from alibi_detect.cd import MMDDrift
import numpy as np
import pandas as pd

from nygaardcodecommentclassification import config

logger = logging.getLogger(__name__)

MONITORING_DATA_DIR = config.DATA_DIR / "monitoring"
INTERIM_DATA_DIR = config.INTERIM_DATA_DIR
REPORTS_DIR = config.REPORTS_DIR / "monitoring"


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


def load_embeddings(language: str, split: str = "train") -> np.ndarray:
    """Load embeddings for a given language and split.

    Args:
        language: One of 'java', 'python', 'pharo'.
        split: One of 'train', 'test'.

    Returns:
        Numpy array of embeddings.

    Raises:
        FileNotFoundError: If the embeddings file doesn't exist.
    """
    emb_path = config.PROCESSED_DATA_DIR / f"embeddings_{language}_{split}.npy"
    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings not found: {emb_path}")

    embeddings = np.load(emb_path)
    logger.info(f"Loaded embeddings shape {embeddings.shape} for {language} {split}")
    return embeddings


def log_prediction(
    text: str, language: str, prediction: list, embedding: Optional[np.ndarray] = None
) -> None:
    """Append a prediction record to monitoring CSV and embeddings file.

    Args:
        text: The input text (combo) that was classified.
        language: The programming language.
        prediction: The predicted labels as a list.
        embedding: The embedding vector of the input text.
    """
    MONITORING_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Log text and labels
    file_path = MONITORING_DATA_DIR / f"{language}_current.csv"
    df = pd.DataFrame([{"combo": text, "labels": str(prediction)}])
    header = not file_path.exists()
    df.to_csv(file_path, mode="a", header=header, index=False)

    # Log embeddings if provided
    if embedding is not None:
        emb_path = MONITORING_DATA_DIR / f"{language}_current_embeddings.npy"

        # Reshape to (1, dim) if it's 1D
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)

        if emb_path.exists():
            # Load existing, append, save
            # Note: This is not efficient for high throughput, but fine for this scope
            try:
                current_embs = np.load(emb_path)
                new_embs = np.vstack([current_embs, embedding])
                np.save(emb_path, new_embs)
            except Exception as e:
                logger.error(f"Failed to append embedding: {e}")
        else:
            np.save(emb_path, embedding)


def simulate_drift_data(
    language: str,
    n_samples: int = 100,
    drift_intensity: float = 0.8,
) -> Path:
    """Generate synthetic drifted data by assigning completely random labels.

    NOTE: This implementation always applies the *random_labels* strategy to
    simulate drift. The former configurable modes (label_swap, label_skew) are
    intentionally removed so that monitoring always uses fully-random label
    assignments for the requested proportion of samples.

    Args:
        language: One of 'java', 'python', 'pharo'.
        n_samples: Number of samples to generate.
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

    original_labels = np.array(original_labels, dtype=object)

    # Apply random-label drift to a subset of samples (drift_intensity)
    drifted_labels = original_labels.copy()
    n_drift = int(n_samples * drift_intensity)
    drift_indices = random.sample(range(n_samples), n_drift)

    # Completely random multilabel assignment for selected indices
    for idx in drift_indices:
        new_label = np.zeros(n_labels, dtype=int)
        # Random number of active labels (1 to n_labels)
        n_active = random.randint(1, max(2, n_labels // 2))
        # Ensure we don't sample more than available labels
        n_active = min(n_active, n_labels)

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
        f"(mode=random_labels, intensity={drift_intensity})"
    )

    return output_path


def simulate_data_drift(
    language: str,
    n_samples: int = 100,
    drift_intensity: float = 0.5,
) -> Path:
    """Generate synthetic data drift by adding Gaussian noise to embeddings.

    Args:
        language: One of 'java', 'python', 'pharo'.
        n_samples: Number of samples to generate.
        drift_intensity: Intensity of noise to add (standard deviation).

    Returns:
        Path to the generated embeddings file.
    """
    MONITORING_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load real embeddings
    embeddings = load_embeddings(language, split="train")

    # Sample embeddings
    if n_samples > len(embeddings):
        indices = np.random.choice(len(embeddings), n_samples, replace=True)
    else:
        indices = np.random.choice(len(embeddings), n_samples, replace=False)

    sampled_embeddings = embeddings[indices]

    # Add Gaussian noise to simulate data drift
    noise = np.random.normal(0, drift_intensity, sampled_embeddings.shape)
    drifted_embeddings = sampled_embeddings + noise

    # Save to monitoring directory
    output_path = MONITORING_DATA_DIR / f"{language}_current_embeddings.npy"
    np.save(output_path, drifted_embeddings)

    logger.info(
        f"Generated {n_samples} data drifted samples for {language} (noise_std={drift_intensity})"
    )

    return output_path


def run_drift_check(language: str) -> dict:
    """Run drift detection comparing training data with current monitoring data.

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

    current_labels = np.array(current_labels, dtype=object)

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

    train_labels = np.stack(train_labels).astype(int)
    current_labels = np.stack(current_labels).astype(int)

    # Run drift checks
    results = {
        "has_drift": False,
        "label_drift_score": 0.0,
        "data_drift_p_value": 1.0,
        "details": {},
    }

    # 1. Label Drift Check
    try:
        # Calculate label frequencies
        train_freq = np.mean(train_labels, axis=0)
        current_freq = np.mean(current_labels, axis=0)

        # Drift score as max absolute difference
        drift_score = np.max(np.abs(train_freq - current_freq))

        results["label_drift_score"] = float(drift_score)
        results["details"]["label_drift"] = {
            "Drift score": drift_score,
            "Method": "Max absolute frequency difference",
            "Train frequencies": train_freq.tolist(),
            "Current frequencies": current_freq.tolist(),
        }

        # Check if drift is significant (threshold: 0.1)
        if drift_score > 0.1:
            results["has_drift"] = True
            logger.warning(f"Label drift detected for {language}: score={drift_score}")

    except Exception as e:
        logger.error(f"Label drift check failed: {e}")
        results["details"]["label_drift_error"] = str(e)

    # 2. Data Drift Check (Alibi Detect MMD)
    try:
        # Load embeddings
        train_embeddings = load_embeddings(language, split="train")
        current_emb_path = MONITORING_DATA_DIR / f"{language}_current_embeddings.npy"

        if current_emb_path.exists():
            current_embeddings = np.load(current_emb_path)

            # Initialize MMD Drift detector
            # We use a subset of training data as reference to speed up if dataset is large
            ref_size = min(len(train_embeddings), 1000)
            ref_indices = np.random.choice(len(train_embeddings), ref_size, replace=False)
            reference_data = train_embeddings[ref_indices].astype(np.float32)

            # Initialize detector
            # backend='tensorflow' or 'pytorch'.
            # Since we have torch installed, we use pytorch backend.
            cd = MMDDrift(reference_data, backend="pytorch", p_val=0.05)

            # Predict drift
            # We also use a subset of current data if it's too large
            curr_size = min(len(current_embeddings), 1000)
            if len(current_embeddings) > curr_size:
                curr_indices = np.random.choice(len(current_embeddings), curr_size, replace=False)
                current_data = current_embeddings[curr_indices].astype(np.float32)
            else:
                current_data = current_embeddings.astype(np.float32)

            drift_preds = cd.predict(current_data)

            is_drift = drift_preds["data"]["is_drift"]
            p_val = drift_preds["data"]["p_val"]

            results["data_drift_p_value"] = float(p_val)
            results["details"]["data_drift"] = {
                "is_drift": bool(is_drift),
                "p_value": float(p_val),
                "threshold": 0.05,
                "method": "MMDDrift (Alibi Detect)",
            }

            if is_drift:
                results["has_drift"] = True
                logger.warning(f"Data drift detected for {language}: p_value={p_val}")
        else:
            logger.warning(
                f"No current embeddings found for {language}. Skipping data drift check."
            )
            results["details"]["data_drift"] = "No embeddings found"

    except Exception as e:
        logger.error(f"Data drift check failed: {e}")
        results["details"]["data_drift_error"] = str(e)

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
    label_status = "DETECTED" if results.get("label_drift_score", 0) > 0.1 else "NOT DETECTED"
    data_status = (
        "DETECTED"
        if results.get("details", {}).get("data_drift", {}).get("is_drift", False)
        else "NOT DETECTED"
    )

    logger.info(f"Drift check for {language} - Label: {label_status}, Data: {data_status}")

    return results


def _generate_drift_report(language: str, results: dict, output_path: Path) -> None:
    """Generate an HTML report summarizing drift detection results.

    Args:
        language: The programming language analyzed.
        results: Dictionary with drift detection results.
        output_path: Path where to save the HTML report.
    """
    labels_list = config.LABELS[language]

    # Determine statuses
    label_drift_detected = results.get("label_drift_score", 0) > 0.1
    data_drift_info = results.get("details", {}).get("data_drift", {})
    # Handle case where data_drift is a string (error/missing) or dict
    if isinstance(data_drift_info, dict):
        data_drift_detected = data_drift_info.get("is_drift", False)
        p_value = data_drift_info.get("p_value", "N/A")
        if isinstance(p_value, float):
            p_value = f"{p_value:.4f}"
    else:
        data_drift_detected = False
        p_value = "N/A"

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>Drift Report - {language.capitalize()}</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; background-color: #f0f2f5; color: #333; }}
        .container {{ max-width: 900px; margin: 40px auto; background: white; padding: 40px; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.08); }}
        h1 {{ color: #1a1a1a; border-bottom: 3px solid #3f51b5; padding-bottom: 15px; margin-top: 0; }}
        h2 {{ color: #444; margin-top: 35px; font-size: 1.4em; border-left: 5px solid #3f51b5; padding-left: 10px; }}
        
        .status-container {{ display: flex; gap: 20px; margin: 25px 0; }}
        .status-card {{ flex: 1; padding: 20px; border-radius: 8px; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }}
        .status-card h3 {{ margin: 0 0 10px 0; font-size: 1.1em; color: #555; }}
        .status-value {{ font-size: 1.2em; font-weight: bold; }}
        
        .drift-detected {{ background-color: #ffebee; border: 1px solid #ffcdd2; color: #c62828; }}
        .no-drift {{ background-color: #e8f5e9; border: 1px solid #c8e6c9; color: #2e7d32; }}
        
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-top: 15px; }}
        .metric-box {{ background-color: #f8f9fa; padding: 20px; border-radius: 8px; border: 1px solid #e9ecef; text-align: center; }}
        .metric-label {{ font-size: 0.9em; color: #666; margin-bottom: 5px; text-transform: uppercase; letter-spacing: 0.5px; }}
        .metric-value {{ font-size: 1.8em; color: #3f51b5; font-weight: 600; }}
        
        .label-list {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 15px 0; }}
        .label-tag {{ background-color: #e8eaf6; color: #3949ab; padding: 6px 14px; border-radius: 20px; font-size: 0.9em; font-weight: 500; }}
        
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; background: white; border-radius: 8px; overflow: hidden; border: 1px solid #eee; }}
        th, td {{ padding: 15px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background-color: #f8f9fa; font-weight: 600; color: #444; }}
        tr:last-child td {{ border-bottom: none; }}
        
        .timestamp {{ text-align: center; color: #888; font-size: 0.85em; margin-top: 40px; border-top: 1px solid #eee; padding-top: 20px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 Drift Detection Report - {language.capitalize()}</h1>

        <div class="status-container">
            <div class="status-card {"drift-detected" if label_drift_detected else "no-drift"}">
                <h3>Label Drift Status</h3>
                <div class="status-value">
                    {"⚠️ DETECTED" if label_drift_detected else "✅ STABLE"}
                </div>
            </div>
            <div class="status-card {"drift-detected" if data_drift_detected else "no-drift"}">
                <h3>Data Drift Status</h3>
                <div class="status-value">
                    {"⚠️ DETECTED" if data_drift_detected else "✅ STABLE"}
                </div>
            </div>
        </div>

        <h2>📊 Label Drift Analysis</h2>
        <div class="metric-grid">
            <div class="metric-box">
                <div class="metric-label">Drift Score</div>
                <div class="metric-value">{results.get("label_drift_score", 0):.4f}</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Threshold</div>
                <div class="metric-value">0.1000</div>
            </div>
        </div>

        <h2>📊 Data Drift Analysis (Alibi Detect)</h2>
        <div class="metric-grid">
            <div class="metric-box">
                <div class="metric-label">P-Value</div>
                <div class="metric-value">{p_value}</div>
            </div>
            <div class="metric-box">
                <div class="metric-label">Threshold</div>
                <div class="metric-value">0.0500</div>
            </div>
        </div>

        <h2>🏷️ Monitored Labels</h2>
        <div class="label-list">
            {"".join(f'<span class="label-tag">{label}</span>' for label in labels_list)}
        </div>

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


def main() -> None:
    """Main function to simulate drift and generate reports for all languages.

    This function:
    1. Iterates through all supported languages (java, python, pharo)
    2. Generates synthetic drifted data for each language
    3. Runs drift detection analysis
    4. Generates HTML reports for each language
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 80)
    print("DRIFT DETECTION AND REPORT GENERATION")
    print("=" * 80)

    for language in config.LANGUAGES:
        print(f"\n{'=' * 80}")
        print(f"Processing: {language.upper()}")
        print(f"{'=' * 80}")

        try:
            # Step 1: Generate synthetic drifted data
            print(f"\n[1/2] Generating synthetic drifted data for {language}...")
            simulate_drift_data(
                language=language,
                n_samples=100,
                drift_intensity=0.8,
            )
            simulate_data_drift(
                language=language,
                n_samples=4,
                drift_intensity=0.01,
            )
            print(f"✓ Drift data generated successfully")

            # Step 2: Run drift check and generate report
            print(f"\n[2/2] Running drift detection and generating report...")
            results = run_drift_check(language)

            # Display results
            print(f"\n📊 Results for {language}:")
            print(f"   Drift Status: {'⚠️ DETECTED' if results['has_drift'] else '✅ NO DRIFT'}")
            print(f"   Drift Score: {results.get('label_drift_score', 'N/A'):.4f}")
            print(f"   Report Path: {results.get('report_path', 'N/A')}")

        except Exception as e:
            print(f"✗ Error processing {language}: {e}")
            logger.exception(f"Error processing {language}")

    print(f"\n{'=' * 80}")
    print("DRIFT DETECTION COMPLETE")
    print(f"{'=' * 80}")
    print(f"\nAll reports have been generated in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
