"""Unit and integration tests for the prediction and evaluation module.

This module tests the complete prediction pipeline including:
- Model discovery from filesystem
- Model loading and inference
- Performance profiling (runtime, FLOPs)
- Metrics computation (F1, precision, recall)
- Submission scoring calculation

Available Test Classes
----------------------
TestDiscoverModels
    Tests for finding trained models in the models directory.
    Validates discovery of both CatBoost and Sentence Transformer models.

TestRetrieveModelInfo
    Tests for organizing discovered models into structured dictionaries
    grouped by model type and feature type.

TestScoreSubmission
    Tests for calculating competition-style scores that balance:
    - Model accuracy (F1 score) - 60% weight
    - Runtime efficiency - 20% weight
    - Computational cost (FLOPs) - 20% weight

TestComputeModelScores
    Tests for computing per-sample classification metrics:
    - Precision: tp / (tp + fp)
    - Recall: tp / (tp + fn)
    - F1: harmonic mean of precision and recall

TestProfilerPrediction
    Tests for measuring inference performance:
    - Prediction runtime (seconds)
    - Computational cost (GFLOPs)
    - Embeddings caching for efficiency

TestRunModelByLang
    Tests for the main prediction orchestrator that:
    - Loads test data and labels
    - Loads trained model
    - Runs profiled predictions
    - Computes evaluation metrics
    - Logs results to MLflow

Key Concepts Tested
-------------------
1. **Model Discovery**: Finding trained models in the models directory
2. **Profiling**: Measuring inference time and computational cost
3. **Evaluation**: Computing classification metrics
4. **Scoring**: Calculating competition-style scores

Mock Strategy
-------------
- joblib.load: Mocked to avoid loading real trained models (can be GBs)
- MLflow: Mocked to avoid database dependencies
- Datasets: Mocked to avoid HuggingFace Hub calls
- Profiler: Partially mocked to test logic without actual profiling overhead
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from nygaardcodecommentclassification.modeling import predict


class TestDiscoverModels:
    """Test the discover_models function.

    Note:
        Scans models directory for CatBoost and Sentence Transformer models.
    """

    @pytest.mark.parametrize(
        "sample_trained_models",
        [
            [{"lang": "java", "type": "catboost"}]  # Crea solo CatBoost per Java
        ],
        indirect=True,
    )
    def test_discover_models_finds_catboost(
        self, temp_models_dir: Path, sample_trained_models: Path, monkeypatch_config: Any
    ) -> None:
        """Test discovery of CatBoost models."""
        models = predict.discover_models()

        assert len(models) == 1
        assert models[0]["type"] == "catboost"
        assert models[0]["lang"] == "java"
        assert models[0]["feature_type"] == "embeddings"
        assert models[0]["path"] == temp_models_dir / "java" / "embeddings" / "catboost.pkl"

    @pytest.mark.parametrize(
        "sample_trained_models",
        [
            [
                {
                    "lang": "python",
                    "type": "sentence_transformer",
                    "model_name": "paraphrase-MiniLM-L3-v2",
                }
            ]  # Crea solo ST per Python
        ],
        indirect=True,
    )
    def test_discover_models_finds_sentence_transformer(
        self, temp_models_dir: Path, sample_trained_models: Path, monkeypatch_config: Any
    ) -> None:
        """Test discovery of Sentence Transformer models."""
        models = predict.discover_models()

        assert len(models) == 1
        assert models[0]["type"] == "sentence_transformer"
        assert models[0]["lang"] == "python"
        assert models[0]["model_name"] == "paraphrase-MiniLM-L3-v2"
        assert (
            models[0]["path"]
            == temp_models_dir
            / "python"
            / "sentence_transformers"
            / "paraphrase-MiniLM-L3-v2"
            / "model.pkl"
        )

    @pytest.mark.parametrize(
        "sample_trained_models",
        [
            [
                {"lang": "java", "type": "catboost"},  # Crea CatBoost per Java
                {
                    "lang": "java",
                    "type": "sentence_transformer",
                    "model_name": "paraphrase-MiniLM-L3-v2",
                },
            ]  # E ST per Java
        ],
        indirect=True,
    )
    def test_discover_models_finds_mixed_models(
        self, temp_models_dir: Path, sample_trained_models: Path, monkeypatch_config: Any
    ) -> None:
        """Test discovery of both CatBoost and Sentence Transformer models."""
        models = predict.discover_models()

        assert len(models) == 2
        assert any(m["type"] == "catboost" for m in models)
        assert any(m["type"] == "sentence_transformer" for m in models)


class TestRetrieveModelInfo:
    """Test the retrieve_model_info function.

    Note:
        This function organizes discovered models into a structured dictionary:
        {(model_type, feature_type): {lang: model_info}}. Purpose is to group
        models by type/features for batch evaluation.
    """

    def test_retrieve_model_info_empty_list(self) -> None:
        """Test retrieve_model_info with empty model list.

        Note:
            Edge case: No models discovered.
        """
        models_dict = predict.retrieve_model_info([])

        assert models_dict == {}

    def test_retrieve_model_info_single_catboost(self, temp_models_dir: Path) -> None:
        """Test retrieve_model_info groups single CatBoost model.

        Args:
            temp_models_dir (Path): Temporary models directory.

        Note:
            Verifies proper initialization of all language slots (Java, Python,
            Pharo) even when only one language has a trained model.
        """
        model_info = {
            "type": "catboost",
            "lang": "java",
            "feature_type": "embeddings",
            "path": temp_models_dir / "java" / "embeddings" / "catboost.pkl",
        }

        models_dict = predict.retrieve_model_info([model_info])

        assert ("catboost", "embeddings") in models_dict
        assert models_dict[("catboost", "embeddings")]["java"] == model_info
        assert models_dict[("catboost", "embeddings")]["python"] is None
        assert models_dict[("catboost", "embeddings")]["pharo"] is None

    def test_retrieve_model_info_multiple_languages(self, temp_models_dir: Path) -> None:
        """Test retrieve_model_info groups models by language.

        Args:
            temp_models_dir (Path): Temporary models directory.
        """
        models = [
            {
                "type": "catboost",
                "lang": "java",
                "feature_type": "embeddings",
                "path": temp_models_dir / "java" / "embeddings" / "catboost.pkl",
            },
            {
                "type": "catboost",
                "lang": "python",
                "feature_type": "embeddings",
                "path": temp_models_dir / "python" / "embeddings" / "catboost.pkl",
            },
        ]

        models_dict = predict.retrieve_model_info(models)

        assert ("catboost", "embeddings") in models_dict
        assert models_dict[("catboost", "embeddings")]["java"] is not None
        assert models_dict[("catboost", "embeddings")]["python"] is not None
        assert models_dict[("catboost", "embeddings")]["pharo"] is None

    def test_retrieve_model_info_sentence_transformer(self, temp_models_dir: Path) -> None:
        """Test retrieve_model_info with Sentence Transformer models.

        Args:
            temp_models_dir (Path): Temporary models directory.
        """
        model_info = {
            "type": "sentence_transformer",
            "lang": "java",
            "feature_type": "sentence_transformer",
            "model_name": "paraphrase-MiniLM-L3-v2",
            "path": temp_models_dir
            / "java"
            / "sentence_transformers"
            / "paraphrase-MiniLM-L3-v2"
            / "model.pkl",
        }

        models_dict = predict.retrieve_model_info([model_info])

        assert ("sentence_transformer", "paraphrase-MiniLM-L3-v2") in models_dict
        assert (
            models_dict[("sentence_transformer", "paraphrase-MiniLM-L3-v2")]["java"] == model_info
        )


class TestScoreSubmission:
    """Test the score_submission function.

    Note:
        Score Formula: score = 0.6 * F1 + 0.2 * runtime_score + 0.2 * flops_score

        Where:
            runtime_score = max((5.0 - avg_runtime) / 5.0, 0)
            flops_score = max((5000.0 - avg_flops) / 5000.0, 0)

        This balances accuracy with efficiency for competition ranking.
    """

    def test_score_submission_perfect_score(self) -> None:
        """Test score with perfect metrics.

        Note:
            Perfect F1=1.0, zero runtime and FLOPs results in score = 1.0.
        """
        avg_f1 = 1.0
        avg_runtime = 0.0
        avg_flops = 0.0

        score = predict.score_submission(avg_f1, avg_runtime, avg_flops)

        assert score == pytest.approx(1.0, abs=0.01)

    def test_score_submission_zero_f1(self) -> None:
        """Test score with zero F1 still gets runtime/flops bonus.

        Note:
            Even with F1=0, efficient models can get up to 0.4 points.
            This encourages optimization even for poor accuracy.
        """
        avg_f1 = 0.0
        avg_runtime = 1.0
        avg_flops = 1000.0

        score = predict.score_submission(avg_f1, avg_runtime, avg_flops)

        # Score = 0.6 * 0 + 0.2 * runtime_score + 0.2 * flops_score
        # runtime_score = (5.0 - 1.0) / 5.0 = 0.8
        # flops_score = (5000.0 - 1000.0) / 5000.0 = 0.8
        # score = 0 + 0.2 * 0.8 + 0.2 * 0.8 = 0.32
        assert score == pytest.approx(0.32, abs=0.01)

    def test_score_submission_medium_metrics(self) -> None:
        """Test score with typical metrics.

        Note:
            Tests calculation with F1=0.8, runtime=2.0s, flops=2000.
        """
        avg_f1 = 0.8
        avg_runtime = 2.0
        avg_flops = 2000.0

        score = predict.score_submission(avg_f1, avg_runtime, avg_flops)

        # Score = 0.6 * F1 + 0.2 * runtime_score + 0.2 * flops_score
        # runtime_score = max((5.0 - 2.0) / 5.0, 0) = 0.6
        # flops_score = max((5000.0 - 2000.0) / 5000.0, 0) = 0.6
        # score = 0.6 * 0.8 + 0.2 * 0.6 + 0.2 * 0.6 = 0.48 + 0.12 + 0.12 = 0.72
        assert score == pytest.approx(0.72, abs=0.01)

    def test_score_submission_clamped_to_zero(self) -> None:
        """Test score doesn't go negative when exceeding max values.

        Note:
            When runtime and flops exceed maximums, their scores are clamped to 0.
        """
        avg_f1 = 0.5
        avg_runtime = 10.0  # Exceeds max_avg_runtime of 5.0
        avg_flops = 10000.0  # Exceeds max_avg_flops of 5000.0

        score = predict.score_submission(avg_f1, avg_runtime, avg_flops)

        # runtime_score = max((5.0 - 10.0) / 5.0, 0) = 0
        # flops_score = max((5000.0 - 10000.0) / 5000.0, 0) = 0
        # score = 0.6 * 0.5 + 0.2 * 0 + 0.2 * 0 = 0.3
        assert score == pytest.approx(0.3, abs=0.01)


class TestComputeModelScores:
    """Test the compute_model_scores function.

    Note:
        Computes per-sample metrics: Precision (tp / (tp + fp)),
        Recall (tp / (tp + fn)), and F1 (harmonic mean of precision and recall).
        For multi-label classification with label-wise aggregation.
    """

    def test_compute_model_scores_perfect_predictions(self) -> None:
        """Test score computation with perfect predictions.

        Note:
            When y_true == y_pred exactly, all metrics should equal 1.0.
        """
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[1, 0, 1], [0, 1, 0]])

        category_scores, f1_mean = predict.compute_model_scores(y_true, y_pred, "java")

        assert len(category_scores) == 2  # 2 samples
        assert f1_mean == pytest.approx(1.0, abs=0.01)
        for score in category_scores:
            assert score["precision"] == pytest.approx(1.0, abs=0.01)
            assert score["recall"] == pytest.approx(1.0, abs=0.01)
            assert score["f1"] == pytest.approx(1.0, abs=0.01)

    def test_compute_model_scores_zero_predictions(self) -> None:
        """Test score computation with zero predictions.

        Note:
            When model predicts all zeros, F1 score should be 0.0.
        """
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[0, 0, 0], [0, 0, 0]])

        category_scores, f1_mean = predict.compute_model_scores(y_true, y_pred, "java")

        assert len(category_scores) == 2
        assert f1_mean == pytest.approx(0.0, abs=0.01)

    def test_compute_model_scores_partial_predictions(self) -> None:
        """Test score computation with partial correct predictions.

        Note:
            Tests scenario where some but not all predictions are correct.
        """
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[1, 0, 0], [0, 1, 0]])  # Missing last label in first sample

        category_scores, f1_mean = predict.compute_model_scores(y_true, y_pred, "java")

        assert len(category_scores) == 2
        assert len(category_scores) == 2
        assert f1_mean == pytest.approx(0.8333, abs=0.01)  # Average F1 should be around 0.8333


class TestProfilerPrediction:
    """Test the profiler_prediction function.

    This function measures:
    1. Prediction runtime (seconds)
    2. Computational cost (GFLOPs)
    3. Embeddings caching for efficiency

    Mock Strategy:
    - Mock model.predict() to avoid real inference
    - Mock embedder.encode() to control embedding generation
    - Test caching logic by counting encode() calls
    """

    def test_profiler_prediction_with_embeddings(self, setfit_model: MagicMock) -> None:
        """Test profiler with embeddings feature type.

        Scenario: CatBoost model requires embeddings from SetFit.
        Verifies embedder is called and predictions are returned.
        """
        # Create mock model
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[1, 0], [0, 1]])

        # Use setfit_model fixture for embedder
        mock_embedder = setfit_model

        # Create test data
        test_texts = ["test1", "test2"]

        y_pred, runtime, gflops = predict.profiler_prediction(
            mock_model, test_texts, "embeddings", iterations=1, embedder=mock_embedder
        )

        assert y_pred is not None
        assert runtime >= 0
        assert gflops >= 0
        assert mock_embedder.encode.called

    def test_profiler_prediction_without_embedder_raises(self) -> None:
        """Test profiler raises error when embedder is required but not provided.

        Error handling: Embeddings feature type requires an embedder.
        Ensures clear error message for missing dependency.
        """
        mock_model = MagicMock()
        test_data = ["test"]

        with pytest.raises(ValueError, match="Embedder is required"):
            predict.profiler_prediction(mock_model, test_data, "embeddings", embedder=None)


class TestRunModelByLang:
    """Test the run_model_by_lang function.

    This is the main prediction orchestrator that:
    1. Loads test data and labels
    2. Loads trained model
    3. Runs profiled predictions
    4. Computes evaluation metrics
    5. Logs results to MLflow

    Mock Strategy:
    - Mock heavy I/O (model loading, dataset loading)
    - Mock MLflow logging
    - Use real metric computation logic
    - This tests orchestration without expensive operations
    """

    def test_run_model_by_lang_catboost(
        self,
        mock_predict_setup: dict[str, Any],
        sample_train_test_data: Path,
        temp_models_dir: Path,
        monkeypatch_config: Any,
    ) -> None:
        """Test run_model_by_lang with CatBoost model returns expected results.

        Full prediction pipeline test for CatBoost:
        - Loads embeddings and labels
        - Runs profiled prediction
        - Returns metrics tuple (gflops, scores, f1, runtime)
        """
        mocks = mock_predict_setup

        # Setup labels with num_samples = num_labels = 7 to match LABELS["java"] length
        # Save as (num_labels, num_samples) so after .T becomes (num_samples, num_labels)
        labels_path = sample_train_test_data / "processed" / "labels_java_test.npy"
        test_labels = np.random.randint(0, 2, (7, 7)).astype(
            np.float32
        )  # (num_labels, num_samples) where num_samples=7
        np.save(labels_path, test_labels)

        # Mock model
        mock_model = MagicMock()
        mocks["joblib_load"].return_value = mock_model

        # Mock profiler - return y_pred with shape (num_samples, num_labels)
        y_pred = np.random.randint(0, 2, (7, 7))  # 7 samples, 7 labels
        mocks["profiler_prediction"].return_value = (y_pred, 1.0, 100.0)

        # Mock dataset with proper slicing support
        mock_ds = MagicMock()
        mock_ds.__getitem__ = MagicMock(return_value={"combo": [f"test {i}" for i in range(7)]})
        mocks["load_dataset"].return_value = {"java_test": mock_ds}

        model_info = {
            "type": "catboost",
            "lang": "java",
            "feature_type": "embeddings",
            "path": temp_models_dir / "java" / "embeddings" / "catboost.pkl",
        }

        # Mock logging to avoid logger not defined error
        with patch("nygaardcodecommentclassification.modeling.predict.logging"):
            result = predict.run_model_by_lang(
                model_info,
                model_info["path"],
                "java",
                "embeddings",
                "catboost",
            )

        assert result is not None
        # Result contains (gflops, category_scores, f1_mean, runtime)
        gflops, category_scores, f1_mean, runtime = result
        assert gflops == 100.0
        assert runtime == 1.0
        assert f1_mean >= 0.0

    def test_run_model_by_lang_sentence_transformer(
        self,
        mock_predict_setup: dict[str, Any],
        sample_train_test_data: Path,
        temp_models_dir: Path,
        monkeypatch_config: Any,
    ) -> None:
        """Test run_model_by_lang with Sentence Transformer model returns expected results."""
        mocks = mock_predict_setup

        # Setup labels with num_samples = num_labels = 5 to match LABELS["python"] length
        # Save as (num_labels, num_samples) so after .T becomes (num_samples, num_labels)
        labels_path = sample_train_test_data / "processed" / "labels_python_test.npy"
        test_labels = np.random.randint(0, 2, (5, 5)).astype(
            np.float32
        )  # (num_labels, num_samples) where num_samples=5
        np.save(labels_path, test_labels)

        # Mock model
        mock_model = MagicMock()
        mock_model.model_body.get_sentence_embedding_dimension.return_value = 384
        mocks["joblib_load"].return_value = mock_model

        # Mock profiler - return y_pred with shape (num_samples, num_labels)
        y_pred = np.random.randint(0, 2, (5, 5))  # 5 samples, 5 labels
        mocks["profiler_prediction"].return_value = (y_pred, 2.0, 200.0)

        # Mock dataset
        mock_ds = MagicMock()
        mock_ds.__getitem__ = MagicMock(return_value={"combo": [f"test {i}" for i in range(5)]})
        mocks["load_dataset"].return_value = {"python_test": mock_ds}

        model_info = {
            "type": "sentence_transformer",
            "lang": "python",
            "feature_type": "sentence_transformer",
            "model_name": "paraphrase-MiniLM-L3-v2",
            "path": temp_models_dir
            / "python"
            / "sentence_transformers"
            / "paraphrase-MiniLM-L3-v2"
            / "model.pkl",
        }

        # Mock logging to avoid logger not defined error
        with patch("nygaardcodecommentclassification.modeling.predict.logging"):
            result = predict.run_model_by_lang(
                model_info,
                model_info["path"],
                "python",
                "sentence_transformer",
                "sentence_transformer",
            )

        assert result is not None
        gflops, category_scores, f1_mean, runtime = result
        assert gflops == 200.0
        assert runtime == 2.0

    def test_run_model_by_lang_missing_labels(
        self, temp_models_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test run_model_by_lang handles missing label files gracefully.

        Error handling: Returns None when labels file doesn't exist.
        Allows partial evaluation when some test sets are missing.
        """
        model_info = {
            "type": "catboost",
            "lang": "java",
            "feature_type": "embeddings",
            "path": temp_models_dir / "java" / "embeddings" / "catboost.pkl",
        }

        # Should return None or handle gracefully without raising
        with patch("nygaardcodecommentclassification.modeling.predict.logging"):
            result = predict.run_model_by_lang(
                model_info,
                model_info["path"],
                "java",
                "embeddings",
                "catboost",
            )

        # Result should be None when labels not found
        assert result is None


# class TestPredictIntegration:
#     """Integration tests for the prediction pipeline.

#     Tests the main() function that:
#     1. Discovers all trained models
#     2. Groups models by type
#     3. Evaluates each model on test data
#     4. Computes aggregate scores
#     5. Logs everything to MLflow

#     These tests verify the complete prediction workflow works end-to-end.
#     """

#     @patch("nygaardcodecommentclassification.modeling.predict.discover_models")
#     @patch("nygaardcodecommentclassification.modeling.predict.mlflow")
#     @patch("nygaardcodecommentclassification.modeling.predict.dagshub")
#     def test_main_no_models_found(
#         self, mock_dagshub, mock_mlflow, mock_discover, caplog
#     ):
#         """Test main function when no models are found.

#         Edge case: Models directory empty or no trained models.
#         Expected: Log warning, exit gracefully without error.
#         """
#         mock_discover.return_value = []
#         mock_mlflow.create_experiment.return_value = "exp-1"
#         mock_mlflow.set_experiment.return_value = None

#         # Mock logging module
#         with patch("nygaardcodecommentclassification.modeling.predict.logging"):
#             predict.main()

#         assert "No models found" in caplog.text or mock_discover.called

#     @patch("nygaardcodecommentclassification.modeling.predict.run_model_by_lang")
#     @patch("nygaardcodecommentclassification.modeling.predict.discover_models")
#     @patch("nygaardcodecommentclassification.modeling.predict.mlflow")
#     @patch("nygaardcodecommentclassification.modeling.predict.dagshub")
#     def test_main_with_models(
#         self,
#         mock_dagshub,
#         mock_mlflow,
#         mock_discover,
#         mock_run_model,
#         temp_models_dir,
#     ):
#         """Test main function with discovered models processes them.

#         Complete pipeline test with mocked models for all languages.
#         Verifies:
#         - Models are discovered
#         - Each model is evaluated
#         - Metrics are computed and logged
#         - MLflow tracking works

#         Mock Benefits:
#         - No need for actual trained models (GB of data)
#         - Fast execution (seconds vs minutes)
#         - Deterministic results
#         - Tests orchestration logic comprehensively
#         """
#         # Setup discovered models for all languages
#         models_data = [
#             {
#                 "type": "catboost",
#                 "lang": "java",
#                 "feature_type": "embeddings",
#                 "path": temp_models_dir / "java" / "embeddings" / "catboost.pkl",
#             },
#             {
#                 "type": "catboost",
#                 "lang": "python",
#                 "feature_type": "embeddings",
#                 "path": temp_models_dir / "python" / "embeddings" / "catboost.pkl",
#             },
#             {
#                 "type": "catboost",
#                 "lang": "pharo",
#                 "feature_type": "embeddings",
#                 "path": temp_models_dir / "pharo" / "embeddings" / "catboost.pkl",
#             },
#         ]

#         # Create directories
#         for model_data in models_data:
#             model_data["path"].parent.mkdir(parents=True, exist_ok=True)
#             model_data["path"].touch()

#         mock_discover.return_value = models_data

#         # Mock run_model_by_lang to return scores
#         mock_run_model.return_value = (
#             100.0,  # gflops
#             [{"lan": "java", "cat": "summary", "precision": 0.9, "recall": 0.85, "f1": 0.87}],  # category_scores
#             0.87,  # f1_mean
#             1.0,  # runtime
#         )

#         # Mock MLflow functions
#         mock_mlflow.create_experiment.return_value = "exp-1"
#         mock_mlflow.set_experiment.return_value = None
#         mock_mlflow.start_run.return_value.__enter__ = MagicMock()
#         mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
#         mock_mlflow.log_metrics.return_value = None
#         mock_mlflow.log_param.return_value = None
#         mock_mlflow.set_tag.return_value = None

#         # Mock logging module
#         with patch("nygaardcodecommentclassification.modeling.predict.logging"):
#             predict.main()

#         # Verify models were processed
#         assert mock_run_model.called
