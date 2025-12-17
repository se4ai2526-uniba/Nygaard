# Model Training

This page describes the model training pipeline and algorithms used in Nygaard.

## Training Overview

The system trains two types of models for each programming language:

1. **CatBoost Classifiers**: Traditional ML on pre-computed embeddings
2. **SetFit Models**: Fine-tuned sentence transformers

## CatBoost Training

### Process
1. Load pre-computed embeddings and labels
2. Hyperparameter tuning with Optuna
3. Cross-validation for model selection
4. Train final model on full training set
5. Log artifacts to MLflow

### Hyperparameters
```python
params = {
    "iterations": trial.suggest_int("iterations", 100, 200),
    "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.5, log=True),
}
```

### Multi-Output Classification
```python
from sklearn.multioutput import MultiOutputClassifier
from catboost import CatBoostClassifier

clf = MultiOutputClassifier(CatBoostClassifier(**params))
```

### Evaluation
- **Metric**: Macro F1-score
- **Cross-validation**: 2-fold CV during tuning
- **Final Evaluation**: Test set performance

## SetFit Training

### Process
1. Load base sentence transformer model
2. Fine-tune on training data with contrastive learning
3. Use multi-target strategy for multi-label classification
4. Save fine-tuned model

### Training Configuration
```python
from setfit import SetFitModel, Trainer, TrainingArguments

training_args = TrainingArguments(
    num_epochs=5,  # Language-specific
    batch_size=32,
    num_iterations=20,
    seed=config.SEED,
)
```

### Base Models
- **paraphrase-MiniLM-L6-v2**: 384-dimensional embeddings
- Fine-tuned separately for each language

## Experiment Tracking

### MLflow Integration
- **Experiments**: Separate experiments per language and model type
- **Parameters**: Hyperparameters, training configuration
- **Metrics**: F1-scores, training time
- **Artifacts**: Trained models, training datasets

### DagsHub Integration
- Remote MLflow server for collaboration
- Model registry for production deployment

## Model Storage

Trained models are saved in `models/{language}/{type}/`:
```
models/
├── java/
│   ├── embeddings/
│   │   └── sentence_transformers/
│   │       └── paraphrase-MiniLM-L3-v2/
│   │           └── model.pkl
│   └── catboost.pkl
├── python/
│   └── ...
└── pharo/
    └── ...
```

## Performance Optimization

- **GPU Support**: Automatic GPU detection for CatBoost and transformers
- **Memory Management**: Efficient batching for large datasets
- **Early Stopping**: Optuna pruning for failed trials
- **Caching**: DVC caching for reproducible pipelines

## Model Validation

- **Cross-validation**: During hyperparameter tuning
- **Test Set Evaluation**: Final performance assessment
- **Data Quality Tests**: Ensure training data integrity
- **Model Quality Tests**: Validate prediction behavior

## Language-Specific Tuning

- **Java**: 5 epochs for SetFit (larger dataset)
- **Python**: 10 epochs for SetFit
- **Pharo**: 10 epochs for SetFit

Different languages have different training requirements based on dataset size and complexity.