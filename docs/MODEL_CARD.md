# Model Card for CatBoost Code Comment Classification

<!-- Provide a quick summary of what the model is/does. -->

This model performs multi-label classification of code comments from Java, Python, and Pharo programming languages using CatBoost classifiers trained on embeddings from paraphrase-MiniLM-L6-v2 finetuned on NLBSE cleaned dataset. It classifies comment sentences into language-specific categories representing different information types found in software documentation.

## Model Details

### Model Description

<!-- Provide a longer summary of what this model is. -->

The Nygaard Code Comment Classification system implements a multi-label text classification task for code comment sentences from software documentation. Three separate CatBoost models process class-level comments from Java, Python, and Pharo, classifying sentences into language-specific categories.

The deployed model uses:
- **CatBoost classifiers** operating on precomputed embeddings from paraphrase-MiniLM-L6-v2 finetuned on NLBSE cleaned dataset
- **Sentence embeddings** from paraphrase-MiniLM-L6-v2 finetuned on NLBSE cleaned dataset for text representation

- **Developed by:** Team Nygaard (se4ai2526-uniba)
- **Model type:** Multi-label Text Classification
- **Language(s):** English (code comments from Java, Python, and Pharo)

### Model Sources

<!-- Provide the basic links for the model. -->

- **Repository:** https://github.com/se4ai2526-uniba/Nygaard
<!-- - **Paper:** NLBSE'26 Code Comment Classification Challenge -->
- **Demo:** LINK TO API

## Uses

<!-- Address questions around how the model is intended to be used, including the foreseeable users of the model and those affected by the model. -->

### Intended Users

The system aims to enhance code comprehension for:
- **Software developers** working with large codebases
- **Development teams** maintaining Java, Python, and Pharo projects
- **Open-source maintainers** managing extensive documentation
- **Technical writers** analyzing documentation patterns
- **Code reviewers** seeking specific information types

### Direct Use

<!-- This section is for the model use without fine-tuning or plugging into a larger ecosystem/app. -->

The model classifies code comments into predefined language-specific categories:

- **Java (7 labels):** Summary, Ownership, Expand, Usage, Pointer, Deprecation, Rational
- **Python (5 labels):** Usage, Parameters, DevelopmentNotes, Expand, Summary
- **Pharo (6 labels):** KeyImplementationPoints, Example, Responsibilities, Intent, KeyMessages, Collaborators

### Downstream Use

<!-- This section is for the model use when fine-tuned for a task, or when plugged into a larger ecosystem/app -->

- Integration into code review tools for automated documentation analysis
- Documentation generation pipelines
- Software maintenance tools with category-filtered search
- Code search and navigation systems
- IDE plugins for comment filtering by type

### Out-of-Scope Use

<!-- This section addresses misuse, malicious use, and uses that the model will not work well for. -->

- Classification of code comments in languages other than Java, Python, or Pharo
- Processing of non-documentation code comments (e.g., commented-out code)
- Real-time processing of very large codebases without adequate computational resources
- Use as a sole source of truth for documentation quality assessment

## Bias, Risks, and Limitations

<!-- This section is meant to convey both technical and sociotechnical limitations. -->

1. **Language Bias:** The model is trained only on Java, Python, and Pharo; results do not generalize to other programming languages
2. **Project Bias:** Training data comes from specific open-source projects and may reflect their documentation practices
3. **Annotation Scope:** Labels are limited to the defined taxonomy and may not capture all comment types

### Recommendations

<!-- This section is meant to convey recommendations with respect to the bias, risk, and technical limitations. -->

Users (both direct and downstream) should be made aware of the risks, biases and limitations of the model. Recommendations:
- Validate predictions on domain-specific data before deployment
- Monitor performance across different comment categories
- Consider retraining on domain-specific data for specialized use cases

<!-- ## How to Get Started with the Model

Use the code below to get started with the model.

```python
import joblib
from sentence_transformers import SentenceTransformer

# Load the embedder and CatBoost model
embedder = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L6-v2")
model = joblib.load("models/java/embeddings/catboost.pkl")    # or python, pharo

# Prepare input (format: "ClassName comment text")
comment = "YourClassName This function returns the maximum value in an array"
embeddings = embedder.encode([comment], show_progress_bar=False)

# Get predictions (binary array for each label)
predictions = model.predict(embeddings)
# Java labels: [summary, Ownership, Expand, usage, Pointer, deprecation, rational]
``` -->

## Training Details

### Training Data

<!-- This should link to a Dataset Card, perhaps with a short stub of information on what the training data is all about as well as documentation related to data pre-processing or additional filtering. -->

Training data comes from the [NLBSE/nlbse26-code-comment-classification](https://huggingface.co/datasets/NLBSE/nlbse26-code-comment-classification) dataset. See the [DATASET_CARD.md](DATASET_CARD.md) for full details.

The dataset contains code comments extracted from 20 open-source software projects across three programming languages. Each comment was manually annotated with one or more applicable labels by expert annotators using language-specific taxonomies with inter-annotator validation.

- **Total samples:** ~9,361 manually labeled sentences
- **Java:** 6,595 sentences (7 labels)
- **Python:** 1,658 sentences (5 labels)
- **Pharo:** 1,108 sentences (6 labels)

### Training Procedure

<!-- This relates heavily to the Technical Specifications. Content here should link to that section when it is relevant to the training procedure. -->

#### Preprocessing

The data cleaning pipeline includes:
1. **Squash Conflicting Labels:** Merge multi-label targets for duplicate comments using logical OR
2. **Remove Duplicates:** Drop remaining duplicate records
3. **Remove Short Comments:** Filter comments shorter than 5 characters
4. **Clean Whitespace:** Normalize whitespace and newlines in comments
5. **Remove Java Extensions:** Strip `.java` file extensions (Java only)
6. **Final Deduplication:** Remove any duplicates created by previous steps

#### Training Hyperparameters

**CatBoost Classifier:**
- **Training regime:** CPU/GPU (automatic detection)
- **Iterations:** 100-200 (Optuna tuned)
- **Learning rate:** 0.01-0.5 (log scale, Optuna tuned)
- **Cross-validation folds:** 2 (to be increased with more trials)
- **Optuna trials:** 1 (to be increased for better hyperparameter search)

**Embedding Model:**
- **Base model:** sentence-transformers/paraphrase-MiniLM-L6-v2 finetuned on the dataset
- **Embedding dimension:** 384
- **Precomputed embeddings used for training**

## Evaluation

<!-- This section describes the evaluation protocols and provides the results. -->

### Testing Data, Factors & Metrics

#### Testing Data

<!-- This should link to a Dataset Card if possible. -->

Test data from the same NLBSE dataset, split per language (java_test, python_test, pharo_test). See [DATASET_CARD.md](DATASET_CARD.md).

#### Factors

<!-- These are the things the evaluation is disaggregating by, e.g., subpopulations or domains. -->

Evaluation is disaggregated by:
- Programming language (Java, Python, Pharo)
- Comment category/label type

#### Metrics

<!-- These are the evaluation metrics being used, ideally with a description of why. -->

- **Precision**
- **Recall**
- **F1 Score** (primary metric)
- **Runtime:** Average inference time in seconds
- **GFLOPs:** Computational cost measurement
- **Final Score:** Weighted combination: `(0.6 × F1) + (0.2 × runtime_score) + (0.2 × flops_score)`

### Results

#### Quantitative Results

**Java Model Performance:**

| Label              | Precision          | Recall             | F1                 |
|--------------------|--------------------|--------------------|--------------------|
| Summary            | 0.869              | 0.872              | 0.871              |
| Ownership          | 0.966              | 1.000              | 0.982              |
| Expand             | 0.346              | 0.456              | 0.393              |
| Usage              | 0.884              | 0.824              | 0.853              |
| Pointer            | 0.400              | 0.016              | 0.031              |
| Deprecation        | 1.000              | 0.700              | 0.824              |
| Rational           | 0.364              | 0.276              | 0.314              |
| **Overall**        | **0.690**          | **0.592**          | **0.610**          |

- **Inference Time:** 6.62 seconds
- **GFLOPs:** 10788.51

**Python Model Performance:**

| Label              | Precision          | Recall             | F1                 |
|--------------------|--------------------|--------------------|--------------------|
| Usage              | 0.720              | 0.648              | 0.682              |
| Parameters         | 0.722              | 0.765              | 0.743              |
| DevelopmentNotes   | 0.274              | 0.531              | 0.362              |
| Expand             | 0.432              | 0.686              | 0.530              |
| Summary            | 0.566              | 0.492              | 0.526              |
| **Overall**        | **0.543**          | **0.624**          | **0.569**          |

- **Inference Time:** 1.94 seconds
- **GFLOPs:** 1499.48

**Pharo Model Performance:**

| Label              | Precision          | Recall             | F1                 |
|--------------------|--------------------|--------------------|--------------------|
| KeyImplementationPoints | 0.545         | 0.429              | 0.480              |
| Example            | 0.892              | 0.831              | 0.860              |
| Responsibilities   | 0.658              | 0.595              | 0.625              |
| Intent             | 0.857              | 0.857              | 0.857              |
| KeyMessages        | 0.400              | 0.800              | 0.533              |
| Collaborators      | 0.200              | 0.286              | 0.235              |
| **Overall**        | **0.592**          | **0.633**          | **0.599**          |

- **Inference Time:** 1.47 seconds
- **GFLOPs:** 1346.32

**Aggregate Metrics:**
- **Mean F1 Score:** 0.592
- **Mean Inference Time:** 3.35 seconds
- **Mean GFLOPs:** 4544.77
- **Final Score:** 0.661

**Model Quality Tests:**
- CatBoost models pass (almost) all minimum functionality, invariance, and directional tests
- Strong performance on case invariance, whitespace normalization, and minor typo handling


## Citation

If you use this model in your research, consider citing the following papers:

**BibTeX:**

```bibtex
@inproceedings{alkaswan2023stacc,
  title={Stacc: Code comment classification using sentencetransformers},
  author={Al-Kaswan, Ali and Izadi, Maliheh and Van Deursen, Arie},
  booktitle={2023 IEEE/ACM 2nd International Workshop on Natural Language-Based Software Engineering (NLBSE)},
  pages={28--31},
  year={2023},
  organization={IEEE}
}

@inproceedings{nlbse2026,
  author={Moritz Mock and Rani, Pooja},
  title={The NLBSE'25 Tool Competition},
  booktitle={Proceedings of The 5th International Workshop on Natural Language-based Software Engineering (NLBSE'25)},
  year={2025}
}
```

**APA:**

Al-Kaswan, A., Izadi, M., & Van Deursen, A. (2023). Stacc: Code comment classification using sentencetransformers. In 2023 IEEE/ACM 2nd International Workshop on Natural Language-Based Software Engineering (NLBSE) (pp. 28-31). IEEE.

## More Information

- Project Repository: https://github.com/se4ai2526-uniba/Nygaard
- Dataset: https://huggingface.co/datasets/NLBSE/nlbse26-code-comment-classification

## Model Card Authors

Team Nygaard - SE4AI 2526 Course, University of Bari

## Model Card Contact

GitHub: https://github.com/se4ai2526-uniba/Nygaard/