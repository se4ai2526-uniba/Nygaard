"""Tests for feature extraction module."""

from unittest.mock import patch

import numpy as np
import pandas as pd

from nygaardcodecommentclassification.features import main


class TestFeatureExtraction:
    """Test suite for feature extraction functionality."""

    

    def test_extract_features_missing_language_continues(self, monkeypatch_config, temp_data_dir, sample_parquet_data_java, java_setfit_model):
        """Test that extraction continues when a language file is missing."""
        raw_dir = temp_data_dir / "raw"
        processed_dir = temp_data_dir / "processed"
        
        # Only create Java files, not Python
        java_train_file = raw_dir / "java_train-00000-of-00001.parquet"
        java_test_file = raw_dir / "java_test-00000-of-00001.parquet"
        
        sample_parquet_data_java.to_parquet(java_train_file)
        sample_parquet_data_java.to_parquet(java_test_file)
        
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            # Return Java model for Java, raise error for Python (file doesn't exist anyway)
            mock_model.return_value = java_setfit_model
            
            # Patch PROCESSED_DATA_DIR and RAW_DATA_DIR to use temp directory
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                with patch("nygaardcodecommentclassification.features.RAW_DATA_DIR", raw_dir):
                    # Execute with multiple languages (only Java exists)
                    main(
                        splits="java_train,java_test,python_train,python_test",
                        text_column="combo",
                        model_name="NLBSE/nlbse26_{lang}"
                    )
        
        # Assert - Java files should exist, Python files should not
        assert (processed_dir / "embeddings_java_train.npy").exists()
        assert (processed_dir / "embeddings_java_test.npy").exists()
        assert not (processed_dir / "embeddings_python_train.npy").exists()
        assert not (processed_dir / "embeddings_python_test.npy").exists()

    def test_extract_features_missing_text_column_continues(self, monkeypatch_config, temp_data_dir, java_setfit_model):
        """Test that extraction continues when text column is missing."""
        raw_dir = temp_data_dir / "raw"
        processed_dir = temp_data_dir / "processed"
        
        # Create parquet data without the required 'combo' column
        bad_data = {
            "index": [1, 2],
            "class": ["TestClass.java", "TestClass2.java"],
            "labels": [[0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        }
        df = pd.DataFrame(bad_data)
        
        java_train_file = raw_dir / "java_train-00000-of-00001.parquet"
        java_test_file = raw_dir / "java_test-00000-of-00001.parquet"
        
        df.to_parquet(java_train_file)
        df.to_parquet(java_test_file)
        
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            mock_model.return_value = java_setfit_model
            
            # Patch PROCESSED_DATA_DIR and RAW_DATA_DIR to use temp directory
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                with patch("nygaardcodecommentclassification.features.RAW_DATA_DIR", raw_dir):
                    # Execute with wrong text column
                    main(
                        splits="java_train,java_test",
                        text_column="combo",  # This column doesn't exist
                        model_name="NLBSE/nlbse26_{lang}"
                    )
        
        # Assert - No files should be created
        assert not (processed_dir / "embeddings_java_train.npy").exists()
        assert not (processed_dir / "embeddings_java_test.npy").exists()

    def test_extract_features_missing_labels_column(self, monkeypatch_config, temp_data_dir, java_setfit_model):
        """Test that extraction works even if labels column is missing."""
        raw_dir = temp_data_dir / "raw"
        processed_dir = temp_data_dir / "processed"
        
        # Create parquet data without labels column
        data_no_labels = {
            "index": [1, 2],
            "class": ["TestClass.java", "TestClass2.java"],
            "combo": ["text1 | TestClass.java", "text2 | TestClass2.java"],
        }
        df = pd.DataFrame(data_no_labels)
        
        java_train_file = raw_dir / "java_train-00000-of-00001.parquet"
        java_test_file = raw_dir / "java_test-00000-of-00001.parquet"
        
        df.to_parquet(java_train_file)
        df.to_parquet(java_test_file)
        
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            mock_model.return_value = java_setfit_model
            
            # Patch PROCESSED_DATA_DIR and RAW_DATA_DIR to use temp directory
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                with patch("nygaardcodecommentclassification.features.RAW_DATA_DIR", raw_dir):
                    # Execute
                    main(
                        splits="java_train,java_test",
                        text_column="combo",
                        model_name="NLBSE/nlbse26_{lang}"
                    )
        
        # Assert - Embeddings should be created, labels should not
        assert (processed_dir / "embeddings_java_train.npy").exists()
        assert (processed_dir / "embeddings_java_test.npy").exists()
        assert not (processed_dir / "labels_java_train.npy").exists()
        assert not (processed_dir / "labels_java_test.npy").exists()

    def test_extract_features_empty_splits(self, monkeypatch_config, temp_data_dir):
        """Test that function handles empty splits gracefully."""
        processed_dir = temp_data_dir / "processed"
        
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                # Execute with empty splits
                main(splits="", model_name="NLBSE/nlbse26_{lang}")
        
        # Assert - No model should be loaded
        mock_model.assert_not_called()


    def test_extract_features_nonexistent_language_skipped(self, monkeypatch_config, temp_data_dir, java_setfit_model):
        """Test that extraction is skipped when all splits for a language are missing."""
        raw_dir = temp_data_dir / "raw"
        processed_dir = temp_data_dir / "processed"
        
        # Don't create any files for any language
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            mock_model.return_value = java_setfit_model
            
            # Patch PROCESSED_DATA_DIR and RAW_DATA_DIR to use temp directory
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                with patch("nygaardcodecommentclassification.features.RAW_DATA_DIR", raw_dir):
                    # Execute with languages that don't have files
                    main(
                        splits="java_train,java_test,python_train,python_test",
                        text_column="combo",
                        model_name="NLBSE/nlbse26_{lang}"
                    )
        
        # Assert - No files should be created for any language
        for lang in ["java", "python"]:
            assert not (processed_dir / f"embeddings_{lang}_train.npy").exists()
            assert not (processed_dir / f"embeddings_{lang}_test.npy").exists()
            assert not (processed_dir / f"labels_{lang}_train.npy").exists()
            assert not (processed_dir / f"labels_{lang}_test.npy").exists()
        
        # Both models should have been attempted to load
        assert mock_model.call_count == 2

    

    def test_extract_features_all_languages(self, monkeypatch_config, temp_data_dir, sample_parquet_data_java, sample_parquet_data_python, sample_parquet_data_pharo, java_setfit_model, python_setfit_model, pharo_setfit_model):
        """Test that extraction works for all languages (Java, Python, Pharo) with realistic data and models."""
        raw_dir = temp_data_dir / "raw"
        processed_dir = temp_data_dir / "processed"
        
        # Create files for all languages with language-specific data
        for lang, data in [("java", sample_parquet_data_java), ("python", sample_parquet_data_python), ("pharo", sample_parquet_data_pharo)]:
            train_file = raw_dir / f"{lang}_train-00000-of-00001.parquet"
            test_file = raw_dir / f"{lang}_test-00000-of-00001.parquet"
            data.to_parquet(train_file)
            data.to_parquet(test_file)
        
        # Map language to its corresponding SetFit model
        models_map = {
            "java": java_setfit_model,
            "python": python_setfit_model,
            "pharo": pharo_setfit_model,
        }
        
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            # Return the appropriate model based on the language
            def get_model_by_lang(model_name):
                for lang, model in models_map.items():
                    if lang in model_name:
                        return model
                raise ValueError(f"Unknown model: {model_name}")
            
            mock_model.side_effect = get_model_by_lang
            
            # Patch PROCESSED_DATA_DIR and RAW_DATA_DIR to use temp directory
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                with patch("nygaardcodecommentclassification.features.RAW_DATA_DIR", raw_dir):
                    # Execute
                    main(
                        splits="java_train,java_test,python_train,python_test,pharo_train,pharo_test",
                        text_column="combo",
                        model_name="NLBSE/nlbse26_{lang}"
                    )
        
        # Assert - Files for all languages should exist
        for lang in ["java", "python", "pharo"]:
            assert (processed_dir / f"embeddings_{lang}_train.npy").exists(), f"Missing embeddings for {lang} train"
            assert (processed_dir / f"embeddings_{lang}_test.npy").exists(), f"Missing embeddings for {lang} test"
            assert (processed_dir / f"labels_{lang}_train.npy").exists(), f"Missing labels for {lang} train"
            assert (processed_dir / f"labels_{lang}_test.npy").exists(), f"Missing labels for {lang} test"
        
        # Verify embeddings are real (from actual SetFit models)
        embeddings_java = np.load(processed_dir / "embeddings_java_train.npy")
        embeddings_python = np.load(processed_dir / "embeddings_python_train.npy")
        embeddings_pharo = np.load(processed_dir / "embeddings_pharo_train.npy")
        assert not np.allclose(embeddings_java, 0)
        assert not np.allclose(embeddings_python, 0)
        assert not np.allclose(embeddings_pharo, 0)
        
        # Verify label shapes match each language
        labels_java = np.load(processed_dir / "labels_java_train.npy")
        labels_python = np.load(processed_dir / "labels_python_train.npy")
        labels_pharo = np.load(processed_dir / "labels_pharo_train.npy")
        assert labels_java.shape == (3, 7)  # Java has 7 labels
        assert labels_python.shape == (3, 5)  # Python has 5 labels
        assert labels_pharo.shape == (3, 4)  # Pharo has 4 labels
        
        # Verify all languages were loaded
        assert mock_model.call_count == 3
        mock_model.assert_any_call("NLBSE/nlbse26_java")
        mock_model.assert_any_call("NLBSE/nlbse26_python")
        mock_model.assert_any_call("NLBSE/nlbse26_pharo")

    def test_extract_features_nonexistent_language_ruby_only(self, monkeypatch_config, temp_data_dir, java_setfit_model):
        """Test that extraction is skipped when requesting a non-existent language (Ruby)."""
        raw_dir = temp_data_dir / "raw"
        processed_dir = temp_data_dir / "processed"
        
        # Don't create any Ruby files (this language doesn't exist in the dataset)
        with patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained") as mock_model:
            mock_model.return_value = java_setfit_model
            
            # Patch PROCESSED_DATA_DIR and RAW_DATA_DIR to use temp directory
            with patch("nygaardcodecommentclassification.features.PROCESSED_DATA_DIR", processed_dir):
                with patch("nygaardcodecommentclassification.features.RAW_DATA_DIR", raw_dir):
                    # Execute with Ruby language that doesn't have files
                    main(
                        splits="ruby_train,ruby_test",
                        text_column="combo",
                        model_name="NLBSE/nlbse26_{lang}"
                    )
        
        # Assert - No files should be created for Ruby
        assert not (processed_dir / "embeddings_ruby_train.npy").exists()
        assert not (processed_dir / "embeddings_ruby_test.npy").exists()
        assert not (processed_dir / "labels_ruby_train.npy").exists()
        assert not (processed_dir / "labels_ruby_test.npy").exists()
        
        # Ruby model should have been attempted to load
        mock_model.assert_called_with("NLBSE/nlbse26_ruby")
