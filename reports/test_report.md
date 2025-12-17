# Test Report - Milestone 3-4

> **Version:** 2.2
> **Updated:** 2025-11-29

---

## Executive Summary

### Tests Key Metrics (Updated)
- **Executed:** 319
- **<span style='color:green'>Passed</span>:** 297
- **<span style='color:red'>Failed</span>:** 22

---

# Details, Findings and Actions

## Config Tests (test_config.py)

### <span style='color:orange'>TestConfigPaths</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| proj_root_exists | Test that PROJ_ROOT is defined as a Path object | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| data_dir_is_path | Test that DATA_DIR is a Path object | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| models_dir_is_path | Test that MODELS_DIR is a Path object | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| reports_dir_is_path | Test that REPORTS_DIR is a Path object | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| raw_data_dir_relative_to_data_dir | Test that RAW_DATA_DIR is under DATA_DIR | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| processed_data_dir_relative_to_data_dir | Test that PROCESSED_DATA_DIR is under DATA_DIR | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestConfigConstants</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| dataset_name_is_string | Test that DATASET_NAME is defined as a non-empty string | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| languages_list | Test that LANGUAGES contains java, python, and pharo | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| feature_types_list | Test that FEATURE_TYPES contains 'embeddings' | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| labels_structure | Test that LABELS dictionary contains java, python, and pharo | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| labels_java | Test Java labels contain 7 categories | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| labels_python | Test Python labels contain 5 categories | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| labels_pharo | Test Pharo labels contain 6 categories | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| seed_constant | Test that SEED is an integer equal to 42 | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| optuna_config | Test Optuna configuration constants are positive integers | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| sentence_transformer_models | Test that SENTENCE_TRANSFORMER_MODELS is a non-empty dictionary | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## Data Quality and Validation Tests (test_data.py)

### <span style='color:orange'>TestBasicDataQuality</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| no_null_comments | Verify 'combo' column has no null values (6 parametrized tests) | **<span style='color:green'>PASSED</span>** (6/6) | No action required. | - | - |
| no_empty_comments | Verify 'combo' column has no empty strings (6 parametrized tests) | **<span style='color:green'>PASSED</span>** (6/6) | No action required. | - | - |
| minimum_comment_length_on_combo | Verify comments meet minimum length requirement on 'combo' field (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (2/6) | Found combos below 10 characters: Python Train (1), Pharo Train (2). | Add minimum length filter in data cleaning pipeline |**<span style='color:green'>YES</span>**  |
| minimum_comment_length_on_comment_sentence | Verify comments meet minimum 5 character length on 'comment_sentence' field (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (4/6) | Found comments below 5 characters: Java Train (17), Python Train (27), Pharo Train (25), Pharo Test (4). | Add minimum length filter in data cleaning pipeline | **<span style='color:green'>YES</span>** |

### <span style='color:orange'>TestSchemaValidation</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| label_dimensions | Verify labels have correct dimensions for each language (6 parametrized tests) | **<span style='color:green'>PASSED</span>** (6/6) | No action required. | - | - |
| labels_are_binary | Verify all label values are 0 or 1 (6 parametrized tests) | **<span style='color:green'>PASSED</span>** (6/6) | No action required. | - | - |
| at_least_one_label_per_sample | Verify each sample has at least one active label (6 parametrized tests) | **<span style='color:green'>PASSED</span>** (6/6) | No action required. | - | - |

### <span style='color:orange'>TestTrainTestConsistency</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| train_test_columns_match | Verify train and test splits have identical columns (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| train_test_label_dimensions_match | Verify train and test have same number of labels (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |

### <span style='color:orange'>TestDeepchecks</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| deepchecks_train_test_validation | Run Deepchecks NLP train-test validation suite (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |

### <span style='color:orange'>TestDuplicatesAndConflicts</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| no_duplicate_combo_values | Verify 'combo' column has no duplicate values (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (4/6) | Java Train: 770 duplicates (325 unique), Java Test: 116 duplicates, Python Train: 40 duplicates, Pharo Train: 18 duplicates. | Implement deduplication in preprocessing pipeline | **<span style='color:green'>YES</span>** |
| no_identical_samples_with_different_labels | Verify identical samples don't have conflicting labels (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (2/6) | **CRITICAL**: Java Train (1 conflict), Java Test (1 conflict). | Merge conflicting labels using logical OR | **<span style='color:green'>YES</span>** |
| train_test_leakage | Verify no data leakage between train and test splits (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |

### <span style='color:orange'>TestCharacterAndPatternValidation</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| frequent_character_substrings | Test for frequent character-level substrings in datasets (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (2/6) | Java Train: 3 frequent character substrings, Java Test: 2 frequent character substrings. May create spurious features. | Remove file extensions in preprocessing | **<span style='color:green'>YES</span>** |
| special_characters_in_combo | Test for special/unusual characters in 'combo' column (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (1/6) | Java Train: Found 1 sample with em-dash (—) Unicode character. Minimal risk. | Add Unicode normalization in cleaning pipeline | **<span style='color:red'>NO</span>** |
| excessive_whitespace | Test for excessive or unusual whitespace patterns (6 parametrized tests) | **<span style='color:red'>FAILED</span>** (2/6) | Java Train: 3467 samples with whitespace issues, Java Test: 436 samples. Issues include multiple spaces, mixed tabs/spaces, leading/trailing whitespace. | Add whitespace normalization in preprocessing pipeline | **<span style='color:green'>YES</span>** |


---

## Dataset Loading and Preprocessing Tests (test_dataset.py)

### <span style='color:orange'>TestDatasetMain</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| main_creates_raw_data_dir | Test that `load_dataset_from_hf` creates raw data directory | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| main_saves_parquet_files | Test that parquet files are saved for each split | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| main_loads_correct_dataset | Test that correct dataset is loaded from HuggingFace Hub | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| main_handles_multiple_splits | Test that all dataset splits are correctly handled | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| main_parquet_content | Test that saved parquet files preserve data integrity | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestSaveDataset</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| save_dataset_creates_directory | Test that `save_dataset` creates interim directory | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| save_dataset_saves_parquet | Test that dataset is correctly saved as parquet | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestSquashConflictingLabels</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| squash_conflicting_labels_merges_conflicts | Test that conflicting labels are merged using logical OR | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| squash_no_conflicts | Test that datasets without conflicts remain unchanged | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| squash_same_labels_not_squashed | Test that duplicates with same labels are not squashed | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestRemoveDuplicateCombos</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| remove_duplicate_combos_keeps_first | Test that only first occurrence of duplicates is kept | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| remove_duplicates_all_unique | Test that unique datasets remain unchanged | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestRemoveShortComments</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| remove_short_comments_default_min_length | Test removal of comments shorter than 5 characters | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| remove_short_comments_custom_min_length | Test with custom minimum length parameter | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestCleanWhitespaceInComments</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| clean_multiple_spaces | Test that multiple spaces are reduced to single space | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| clean_leading_trailing_whitespace | Test removal of leading and trailing whitespace | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestCleanComboWhitespaceSingle</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| clean_tabs_to_spaces | Test that tabs are converted to spaces | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| clean_multiple_newlines | Test that multiple consecutive newlines are handled | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| clean_mixed_whitespace | Test cleaning of mixed whitespace issues | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| clean_empty_string | Test handling of empty string | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| clean_none_value | Test handling of None value | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestRemoveJavaExtensionSingle</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| remove_java_extension | Test that .java extension is removed | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| no_java_extension | Test that strings without .java are unchanged | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| java_in_middle | Test that .java in middle of string is not removed | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| empty_string | Test handling of empty string | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestCleanWhitespaceInCombo</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| clean_combo_whitespace | Test that combo column whitespace is cleaned | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| missing_combo_column | Test handling when combo column is missing | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestRemoveJavaExtension</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| remove_java_extension_java_split | Test that .java extension is removed for Java splits | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| no_removal_python_split | Test that .java is NOT removed for Python splits | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| no_removal_pharo_split | Test that .java is NOT removed for Pharo splits | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestCleanDataset</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| clean_dataset_applies_all_steps | Test that all cleaning steps are applied in sequence | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestCleanCommand</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| clean_command_loads_all_splits | Test that clean command loads all expected splits | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## Feature Extraction Tests (test_features.py)

### <span style='color:orange'>TestFeatureExtraction</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| extract_features_missing_file_raises | Test that FileNotFoundError is raised when data files are missing | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| extract_features_missing_text_column_raises | Test that ValueError is raised when 'combo' column is missing | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| extract_features_missing_labels_column | Test extraction proceeds when labels column is missing | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| extract_features_empty_splits | Test behavior with empty splits parameter | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| extract_features_missing_files_raises | Test that FileNotFoundError is raised when no files exist | **<span style='color:green'>PASSED</span>** | No action required.  | - | - |
| extract_features_unsupported_language_raises | Test that FileNotFoundError is raised for unsupported language | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## Integration Tests (test_integration.py)

### <span style='color:orange'>TestCompletePipelineAllLanguages</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| full_pipeline_all_languages | Test pipeline (load → extract → train → predict) for Java, Python, Pharo | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| full_pipeline_with_cleaning_all_languages | Test complete pipeline (load → clean → extract → train → predict) for Java, Python, Pharo | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## Training and Model Tests (test_train.py)

### <span style='color:orange'>TestLoadFeaturesAndLabelsCatBoost</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| load_features_and_labels_successfully | Test successful loading of embeddings and labels from disk | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| load_features_embeddings_not_found | Test FileNotFoundError when embeddings file is missing | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| load_features_labels_not_found | Test FileNotFoundError when labels file is missing | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| load_features_invalid_feature_type | Test FileNotFoundError with invalid feature type | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| load_features_python_split | Test loading features for Python language split (5 labels) | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestTrainCatBoost</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| train_catboost_successfully | Test CatBoost training with Optuna hyperparameter tuning and model saving | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestTrainSentenceTransformer</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| train_sentence_transformer_loads_dataset | Test that Sentence Transformer training loads dataset correctly | **<span style='color:green'>PASSED</span>** | No action required.  | - | - |
| train_sentence_transformer_model_loading_failure | Test error handling when SetFit model cannot be loaded | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## Model Behavior Tests (test_model.py)

### <span style='color:orange'>TestMinimumFunctionalityCatBoost</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| minimum_functionality_java | Test Java CatBoost model on 3 multi-label examples | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| minimum_functionality_python | Test Python CatBoost model on 3 multi-label examples | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| minimum_functionality_pharo | Test Pharo CatBoost model on 3 multi-label examples | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |

### <span style='color:orange'>TestMinimumFunctionalitySentenceTransformer</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| minimum_functionality_java_st | Test Java ST model: "function that takes an array and return the maximum value" | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| minimum_functionality_java_st | Test Java ST model: "This method is deprecated and should not be used" | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| minimum_functionality_java_st | Test Java ST model: "test that we can start with namenodes on the same cluster" | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| minimum_functionality_python_st | Test Python ST model: "Param: An int used as a counter" | **<span style='color:red'>FAILED</span>** | Predictions do not match expected labels. | Re-train model | **<span style='color:red'>NO</span>** |
| minimum_functionality_python_st | Test Python ST model: "Use this class if you want to serialize objects to JSON format" | **<span style='color:red'>FAILED</span>** | Predictions do not match expected labels. | Re-train model | **<span style='color:red'>NO</span>** |
| minimum_functionality_python_st | Test Python ST model: "response from being loaded in a frame in any site, set the frame" | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| minimum_functionality_pharo_st | Test Pharo ST model: "This example shows how to use" | **<span style='color:red'>FAILED</span>** | Predictions do not match expected labels. | Re-train model | **<span style='color:red'>NO</span>** |
| minimum_functionality_pharo_st | Test Pharo ST model: "i allow elements to optimize working with children for different cases" | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| minimum_functionality_pharo_st | Test Pharo ST model: "then i execute those methods with the example as a receiver" | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestInvarianceCatBoost</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| invariance_case_changes | Test robustness to case changes for Java, Python, Pharo (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| invariance_whitespace | Test robustness to whitespace changes for Java, Python, Pharo (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| invariance_minor_typos | Test robustness to minor typos for Java, Python, Pharo (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |

### <span style='color:orange'>TestInvarianceSentenceTransformer</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| invariance_case_changes_st | Test robustness to case changes for Java, Python, Pharo ST (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| invariance_whitespace_st | Test robustness to whitespace changes for Java, Python, Pharo ST (3 parametrized tests) | **<span style='color:green'>PASSED</span>** (3/3) | No action required. | - | - |
| invariance_minor_typos_st | Test Java ST robustness to typos | **<span style='color:red'>FAILED</span>** | Single typo changes all predictions. | Re-train model | **<span style='color:red'>NO</span>** |
| invariance_minor_typos_st | Test Python ST robustness to typos | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| invariance_minor_typos_st | Test Pharo ST robustness to typos | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestDirectionalCatBoost</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| directional_add_keyword | Test Java: adding "@deprecated" increases deprecation label probability | **<span style='color:red'>FAILED</span>** | The predictions after deprecation index changed unexpectedly. | Re-train model | **<span style='color:red'>NO</span>** |
| directional_add_keyword | Test Python: adding "If you want to:" increases DevelopmentNotes probability | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| directional_add_keyword | Test Pharo: adding "example" increases Example label probability | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestDirectionalSentenceTransformer</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| directional_add_keyword_st | Test Java ST: adding "@deprecated" increases deprecation probability | **<span style='color:green'>PASSED</span>** | Java ST responds correctly to this keyword. | - | - |
| directional_add_keyword_st | Test Python ST: adding "DevelopmentNotes" increases corresponding probability | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| directional_add_keyword_st | Test Pharo ST: adding "Example" increases Example label probability | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## Prediction and Inference Tests (test_predict.py)

### <span style='color:orange'>TestDiscoverModels</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| discover_models_finds_catboost | Test discovery of CatBoost models in models directory | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| discover_models_finds_sentence_transformer | Test discovery of Sentence Transformer models | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| discover_models_finds_mixed_models | Test discovery of both CatBoost and ST models | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestRetrieveModelInfo</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| retrieve_model_info_empty_list | Test with empty model list | **<span style='color:green'>PASSED</span>** | Edge case handled. | - | - |
| retrieve_model_info_single_catboost | Test grouping single CatBoost model | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| retrieve_model_info_multiple_languages | Test grouping models by language | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| retrieve_model_info_sentence_transformer | Test with Sentence Transformer models | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestScoreSubmission</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| score_submission_perfect_score | Test score calculation with perfect metrics | **<span style='color:green'>PASSED</span>** | Scoring formula works correctly. | - | - |
| score_submission_zero_f1 | Test score with zero F1 but good runtime/flops | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| score_submission_medium_metrics | Test score with typical metrics | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| score_submission_clamped_to_zero | Test score doesn't go negative when exceeding limits | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestComputeModelScores</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| compute_model_scores_perfect_predictions | Test metrics with perfect predictions | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| compute_model_scores_zero_predictions | Test metrics with zero predictions | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| compute_model_scores_partial_predictions | Test metrics with partial correct predictions | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestProfilerPrediction</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| profiler_prediction_with_embeddings | Test profiler with embeddings feature type | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| profiler_prediction_without_embedder_raises | Test error when embedder is required but not provided | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

### <span style='color:orange'>TestRunModelByLang</span>

| Test Name | Purpose | Result | Analysis | Proposed Solution | Adopted? |
|-----------|---------|--------|----------------------|-------------------|----------|
| run_model_by_lang_catboost | Test end-to-end prediction with CatBoost model | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| run_model_by_lang_sentence_transformer | Test end-to-end prediction with ST model | **<span style='color:green'>PASSED</span>** | No action required. | - | - |
| run_model_by_lang_missing_labels | Test handling of missing label files | **<span style='color:green'>PASSED</span>** | No action required. | - | - |

---

## REST API Tests (test_api.py) 

### <span style='color:orange'>TestGetModelsEndpoint</span>

Comprehensive testing of the `GET /models` endpoint for retrieving available ML models.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_get_models_success | Verify endpoint returns HTTP 200 with valid response structure | **<span style='color:green'>PASSED</span>** | Response includes timestamp, method, URL, status-code, message, and data fields | - |
| test_get_models_returns_all_languages | Verify all configured languages (java, python, pharo) are returned | **<span style='color:green'>PASSED</span>** | Each language maps to list of available models | - |
| test_get_models_timestamp_format | Verify response timestamp is valid ISO 8601 format | **<span style='color:green'>PASSED</span>** | timestamp field is correctly formatted | - |
| test_get_models_message_content | Verify response message describes the operation | **<span style='color:green'>PASSED</span>** | Message contains "models" or "retrieved" | - |

**Summary:** 4/4 passed | GET /models endpoint fully functional

---

### <span style='color:orange'>TestGetLanguagesEndpoint</span>

Testing of the `GET /languages` endpoint for retrieving supported programming languages.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_get_languages_success | Verify endpoint returns HTTP 200 with languages list | **<span style='color:green'>PASSED</span>** | Successful retrieval of supported languages | - |
| test_get_languages_returns_configured_languages | Verify returned languages match configuration | **<span style='color:green'>PASSED</span>** | Returns ["java", "python", "pharo"] as configured | - |
| test_get_languages_response_structure | Verify complete response structure with all required fields | **<span style='color:green'>PASSED</span>** | All fields (timestamp, method, url, status-code, message, data) present | - |
| test_get_languages_method_is_get | Verify HTTP method field is "GET" | **<span style='color:green'>PASSED</span>** | Method field correctly set | - |

**Summary:** 4/4 passed | GET /languages endpoint fully functional

---

### <span style='color:orange'>TestPredictEndpointSuccess</span>

Testing of successful POST /predict requests with various inputs and languages.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_predict_all_languages[java] | Test prediction for Java language | **<span style='color:green'>PASSED</span>** | Language correctly returned in response | - |
| test_predict_all_languages[python] | Test prediction for Python language | **<span style='color:green'>PASSED</span>** | Language correctly returned in response | - |
| test_predict_all_languages[pharo] | Test prediction for Pharo language | **<span style='color:green'>PASSED</span>** | Language correctly returned in response | - |
| test_predict_single_text | Test prediction with single text input | **<span style='color:green'>PASSED</span>** | Single result returned correctly | - |
| test_predict_multiple_texts | Test prediction with multiple text inputs | **<span style='color:green'>PASSED</span>** | Batch processing works correctly | - |
| test_predict_response_structure | Verify complete response structure | **<span style='color:green'>PASSED</span>** | model_used, language, results fields all present | - |
| test_predict_result_structure | Verify individual prediction result structure | **<span style='color:green'>PASSED</span>** | Each result has "text" and "labels" fields | - |
| test_predict_default_model_type | Verify model_type defaults to "catboost" when omitted | **<span style='color:green'>PASSED</span>** | Default value correctly applied | - |

**Summary:** 8/8 passed | POST /predict endpoint success cases fully functional

---

### <span style='color:orange'>TestPredictEndpointValidation</span>

Testing input validation and error handling for POST /predict.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_predict_missing_texts_field | Verify error when "texts" field missing | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 (Unprocessable Entity) | Pydantic validation working |
| test_predict_missing_language_field | Verify error when "language" field missing | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_empty_texts_list | Verify error when "texts" is empty list | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 - min_length=1 validation | - |
| test_predict_invalid_language | Verify error with unsupported language | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 - Literal constraint violated | - |
| test_predict_invalid_model_type | Verify error with unsupported model type | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_extra_fields_rejected | Verify extra fields are rejected (strict validation) | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 - extra="forbid" enforced | Security: Prevents injection |
| test_predict_texts_wrong_type | Verify error when "texts" is not a list | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | Type validation working |
| test_predict_texts_with_non_string_items | Verify error when "texts" contains non-strings | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_null_values | Verify error with null/None values | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[PYTHON] | Verify case sensitivity: "PYTHON" invalid | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | Case-sensitive language codes |
| test_predict_invalid_language_variations[Python] | Verify case sensitivity: "Python" invalid | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[py] | Verify abbreviations not accepted | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[java ] | Verify trailing spaces rejected | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[ python] | Verify leading spaces rejected | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[empty] | Verify empty string rejected | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[c++] | Verify unsupported language: C++ | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |
| test_predict_invalid_language_variations[rust] | Verify unsupported language: Rust | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |

**Summary:** 18/18 passed | Input validation comprehensive and strict

---

### <span style='color:orange'>TestPredictEndpointEdgeCases</span>

Testing edge cases and boundary conditions.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_predict_very_long_text | Test with very long input (24,000 chars) | **<span style='color:green'>PASSED</span>** | API handles large payloads | - |
| test_predict_special_characters | Test with special chars: @, /*, #, XML, unicode emoji | **<span style='color:green'>PASSED</span>** | Special character handling robust | - |
| test_predict_empty_string_in_texts | Test with empty string in texts list | **<span style='color:green'>PASSED</span>** | Accepted - model handles it | - |
| test_predict_whitespace_only_text | Test with whitespace-only input | **<span style='color:green'>PASSED</span>** | Accepted - model handles it | - |
| test_predict_many_texts | Test batch processing with 100 texts | **<span style='color:green'>PASSED</span>** | Batch processing scalable | Performance tested |

**Summary:** 5/5 passed | Edge cases handled gracefully

---

### <span style='color:orange'>TestErrorHandling</span>

Testing API error handling and HTTP status codes.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_predict_model_error_returns_500 | Verify model runtime errors return proper status | **<span style='color:green'>PASSED</span>** | Returns status-code 500 with error message | Error propagation works |
| test_predict_value_error_returns_400 | Verify ValueError returns 400 Bad Request | **<span style='color:green'>PASSED</span>** | Properly distinguishes client errors | - |
| test_nonexistent_endpoint_returns_404 | Verify 404 for non-existent routes | **<span style='color:green'>PASSED</span>** | Returns HTTP 404 | - |
| test_wrong_http_method | Verify 405 for wrong HTTP methods | **<span style='color:green'>PASSED</span>** | Returns HTTP 405 Method Not Allowed | - |
| test_invalid_json_body | Verify error handling for malformed JSON | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 | - |

**Summary:** 5/5 passed | Comprehensive error handling

---

### <span style='color:orange'>TestResponseContentTypes</span>

Testing response content types and headers.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_models_returns_json | Verify /models returns application/json | **<span style='color:green'>PASSED</span>** | Correct content-type header | - |
| test_languages_returns_json | Verify /languages returns application/json | **<span style='color:green'>PASSED</span>** | Correct content-type header | - |
| test_predict_returns_json | Verify /predict returns application/json | **<span style='color:green'>PASSED</span>** | Correct content-type header | - |
| test_cors_headers_present | Verify CORS configuration enabled | **<span style='color:green'>PASSED</span>** | CORS middleware active | Client-agnostic API |

**Summary:** 4/4 passed | Content types and headers correct

---

### <span style='color:orange'>TestPydanticSchemas</span>

Testing Pydantic schema validation and type checking.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_prediction_request_valid | Test creating valid PredictionRequest | **<span style='color:green'>PASSED</span>** | Schema validation working | - |
| test_prediction_request_default_model_type | Test default value for model_type | **<span style='color:green'>PASSED</span>** | Defaults to "catboost" | - |
| test_prediction_request_invalid_language_raises | Test ValidationError on invalid language | **<span style='color:green'>PASSED</span>** | Pydantic enforces Literal constraint | - |
| test_prediction_request_empty_texts_raises | Test ValidationError on empty list | **<span style='color:green'>PASSED</span>** | min_length=1 enforced | - |
| test_prediction_request_extra_fields_raises | Test ValidationError on extra fields | **<span style='color:green'>PASSED</span>** | extra="forbid" enforced | - |

**Summary:** 5/5 passed | Schema validation comprehensive

---

### <span style='color:orange'>TestLanguageSpecific</span>

Testing language-specific predictions and label validation.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_language_has_correct_labels[java] | Verify Java has 7 correct labels | **<span style='color:green'>PASSED</span>** | Labels match config | - |
| test_language_has_correct_labels[python] | Verify Python has 5 correct labels | **<span style='color:green'>PASSED</span>** | Labels match config | - |
| test_language_has_correct_labels[pharo] | Verify Pharo has 6 correct labels | **<span style='color:green'>PASSED</span>** | Labels match config | - |
| test_predict_returns_valid_labels_for_language[java] | Verify predictions return valid Java labels | **<span style='color:green'>PASSED</span>** | All returned labels in valid set | - |
| test_predict_returns_valid_labels_for_language[python] | Verify predictions return valid Python labels | **<span style='color:green'>PASSED</span>** | All returned labels in valid set | - |
| test_predict_returns_valid_labels_for_language[pharo] | Verify predictions return valid Pharo labels | **<span style='color:green'>PASSED</span>** | All returned labels in valid set | - |

**Summary:** 6/6 passed | Language-specific validation working

---

### <span style='color:orange'>TestConcurrentRequests</span>

Testing concurrent request handling and thread safety.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_multiple_concurrent_get_requests | Test 20 concurrent GET /models requests | **<span style='color:green'>PASSED</span>** | All requests succeed with ThreadPoolExecutor | Async handling working |
| test_multiple_concurrent_predict_requests | Test 20 concurrent POST /predict requests | **<span style='color:green'>PASSED</span>** | No race conditions or errors | Thread pool prevents blocking |
| test_mixed_concurrent_requests | Test 15 mixed concurrent GET/POST requests | **<span style='color:green'>PASSED</span>** | Mixed workload handled correctly | Async architecture scales |

**Summary:** 3/3 passed | Concurrent request handling robust

---

### <span style='color:orange'>TestOpenAPIDocumentation</span>

Testing OpenAPI/Swagger documentation endpoints.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_openapi_schema_available | Verify OpenAPI JSON schema endpoint | **<span style='color:green'>PASSED</span>** | /openapi.json returns valid schema | - |
| test_openapi_contains_all_endpoints | Verify all endpoints in OpenAPI schema | **<span style='color:green'>PASSED</span>** | /models, /languages, /predict documented | - |
| test_docs_endpoint_available | Verify Swagger UI available at /docs | **<span style='color:green'>PASSED</span>** | Interactive API documentation | - |
| test_redoc_endpoint_available | Verify ReDoc available at /redoc | **<span style='color:green'>PASSED</span>** | Alternative API documentation | - |

**Summary:** 4/4 passed | API documentation complete

---

### <span style='color:orange'>TestDataSerialization</span>

Testing JSON serialization and data type handling.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_response_serializes_http_status | Verify HTTPStatus enum serializes correctly | **<span style='color:green'>PASSED</span>** | status-code is integer (200, 400, 500, etc) | - |
| test_prediction_results_are_serializable | Verify predictions serialize to valid JSON | **<span style='color:green'>PASSED</span>** | No serialization errors | - |

**Summary:** 2/2 passed | Data serialization working

---

### <span style='color:orange'>TestHealthStatus</span>

Testing API health and availability.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_api_is_responsive | Verify API responds to requests | **<span style='color:green'>PASSED</span>** | HTTP 200 response | - |
| test_api_handles_rapid_requests | Test 50 rapid sequential GET /languages requests | **<span style='color:green'>PASSED</span>** | All succeed without degradation | Stability verified |

**Summary:** 2/2 passed | API stable and responsive

---

### <span style='color:orange'>TestMonitoringEndpoints</span>

Testing of the monitoring and drift detection endpoints.

| Test Name | Purpose | Result | Analysis | Notes |
|-----------|---------|--------|----------|-------|
| test_get_monitoring_languages | Verify retrieval of supported languages for monitoring | **<span style='color:green'>PASSED</span>** | Returns correct language list | - |
| test_trigger_drift_simulation_invalid_language | Verify error handling for invalid language in simulation | **<span style='color:green'>PASSED</span>** | Returns HTTP 400 | - |
| test_trigger_drift_check_success | Verify drift check trigger and result structure | **<span style='color:green'>PASSED</span>** | Returns drift status and score | - |
| test_trigger_drift_check_invalid_language | Verify error handling for invalid language in check | **<span style='color:green'>PASSED</span>** | Returns HTTP 400 | - |
| test_get_drift_report_not_found | Verify 404 when report does not exist | **<span style='color:green'>PASSED</span>** | Correctly handles missing reports | - |
| test_clear_drift_data_success | Verify clearing of monitoring data | **<span style='color:green'>PASSED</span>** | Data deletion confirmed | - |
| test_clear_drift_data_invalid_language | Verify error handling for invalid language in clear data | **<span style='color:green'>PASSED</span>** | Returns HTTP 400 | - |
| test_clear_drift_data_idempotency | Verify clearing data is idempotent (succeeds if no data) | **<span style='color:green'>PASSED</span>** | Returns success even if files missing | - |
| test_trigger_drift_simulation_validation_n_samples | Verify validation for n_samples (min/max) | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 for invalid values | - |
| test_trigger_drift_simulation_validation_drift_intensity | Verify validation for drift_intensity (0.0-1.0) | **<span style='color:green'>PASSED</span>** | Returns HTTP 422 for invalid values | - |
| test_trigger_drift_simulation_training_data_not_found | Verify 404 when training data missing for simulation | **<span style='color:green'>PASSED</span>** | Returns HTTP 404 with detail | - |
| test_trigger_drift_simulation_generic_error | Verify 500 handling for simulation errors | **<span style='color:green'>PASSED</span>** | Returns HTTP 500 with detail | - |
| test_trigger_drift_check_monitoring_data_not_found | Verify 404 when monitoring data missing for check | **<span style='color:green'>PASSED</span>** | Returns HTTP 404 with detail | - |
| test_trigger_drift_check_generic_error | Verify 500 handling for drift check errors | **<span style='color:green'>PASSED</span>** | Returns HTTP 500 with detail | - |
| test_clear_drift_data_generic_error | Verify 500 handling for data clearing errors | **<span style='color:green'>PASSED</span>** | Returns HTTP 500 with detail | - |

**Summary:** 15/15 passed | Monitoring endpoints fully functional and robust

---