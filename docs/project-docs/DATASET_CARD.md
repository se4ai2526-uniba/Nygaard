# Dataset Card for NLBSE26 Code Comment Classification

## Dataset Summary

The NLBSE26 Code Comment Classification dataset contains code comments from three programming languages (Java, Python, and Pharo) annotated with multi-label classifications. Each comment is labeled with one or more categories describing its type (e.g., usage information, deprecation notes, examples, etc.).

This dataset is designed to support machine learning research on code comment understanding and automated classification tasks, with applications in software maintenance, documentation generation, and code comprehension.

**Dataset Source:** [NLBSE/nlbse26-code-comment-classification](https://huggingface.co/datasets/NLBSE/nlbse26-code-comment-classification)

---

## Dataset Details

### Dataset Description

- **Curated by:** NLBSE (Natural Language-Based Software Engineering) organizers
- **Language:** English
- **License:** Not specified
- **Size Categories:** ~10,000 samples
- **Task Categories:** Text Classification, Multi-label Classification
- **Supported Languages:** Java, Python, Pharo

### Data Fields

Each record in the dataset contains the following fields:

| Field | Type | Description |
|-------|------|-------------|
| `combo` | `string` | The class name appended to the sentence string, used to train the baselines |
| `Class` | `string` |  Class name referring to the source code file where the sentence comes from |
| `labels` | `list[int]` | Is the ground-truth category, it is a binary list that a single sample belongs to. Each sample belongs one or more categories |
| `comment_sentence` | `string` | The actual sentence string, which is part of a (multi-line) class comment

### Label Definitions

Labels vary by programming language:

**Java (7 labels):**

- `summary`: A brief description of the behavior of the code
- `Ownership`: Describes the authors and the ownership with different granularity (methods, classes or files).
- `Expand`: Aims to describe the associated code.
- `usage`: Describes how to use the code
- `Pointer`: Points to related code or resources
- `deprecation`: Indicates deprecated code
- `rational`: Explains the reasoning behind the implementation

**Python (5 labels):**

- `Usage`: Describes usage of the code
- `Parameters`: Documents function/method parameters
- `DevelopmentNotes`: Contains notes for developers
- `Expand`: Provides detailed explanations
- `Summary`: Summarizes the functionality

**Pharo (6 labels):**

- `Keyimplementationpoints`: Highlights key implementation details
- `Example`: Provides code examples
- `Responsibilities`: Describes object responsibilities
- `Intent`: Explains the intent or purpose
- `Keymessages`: Documents key messages or methods
- `Collaborators`: Lists collaborating objects/classes

---

## Dataset Structure

The dataset is split into training and testing sets for each language:

- **Splits:** `train`, `test`
- **Languages:** `java`, `python`, `pharo`


---

## Dataset Creation

### Curation Rationale

The dataset was created to support research in:

- Automatic code comment classification
- Machine learning models for software maintenance tasks

### Source Data

Comments were extracted from open-source software projects across three programming languages:

- Java projects
- Python projects
- Pharo (Smalltalk dialect) projects

### Annotations

Each comment was manually annotated with one or more applicable labels. The annotation scheme reflects common types of information found in code comments across different programming languages.

**Annotation Process:**

- Multi-label assignment (one comment can have multiple labels)
- Language-specific label taxonomies
- Quality assurance through duplicate handling and conflict resolution

---

## Data Quality Issues

During data validation, the following issues were identified in the original dataset:

### Duplicate and Conflicting Records

- **Java Train:** 770 duplicate `combo` values (325 unique), with 1 conflicting label case
- **Java Test:** 116 duplicate `combo` values, with 1 conflicting label case
- **Python Train:** 40 duplicate `combo` values
- **Pharo Train:** 18 duplicate `combo` values

### Short Comments

- **Combo field (< 10 characters):** Python Train (1), Pharo Train (2)
- **Comment sentence (< 5 characters):** Java Train (17), Python Train (27), Pharo Train (25), Pharo Test (4)

### Whitespace Issues

- **Java Train:** 3,467 samples with excessive whitespace (multiple spaces, mixed tabs/spaces, leading/trailing whitespace)
- **Java Test:** 436 samples with whitespace issues

### Character Pattern Issues

- **Java Train:** 3 frequent character substrings (e.g., `.java` file extensions)
- **Java Test:** 2 frequent character substrings
- **Java Train:** 1 sample with Unicode em-dash (—) character

---

## Uses

### Primary Uses

- Multi-label text classification research
- Training and evaluating machine learning models for code comment analysis
- Studying differences in documentation practices across programming languages


---

## Dataset Limitations

1. **Language Bias:** The dataset represents only three programming languages; results may not generalize to others
2. **Project Bias:** Comments come from specific open-source projects and may reflect their documentation practices
3. **Annotation Scope:** Labels are limited to the defined taxonomy and may not capture all comment types

---

## Steps

To use this dataset in your project:

```python
from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("NLBSE/nlbse26-code-comment-classification")
```

---


## Citation

If you use this dataset in your research, please cite:

---

```bibtex
@inproceedings{alkaswan2023stacc,
  title={Stacc: Code comment classification using sentencetransformers},
  author={Al-Kaswan, Ali and Izadi, Maliheh and Van Deursen, Arie},
  booktitle={2023 IEEE/ACM 2nd International Workshop on Natural Language-Based Software Engineering (NLBSE)},
  pages={28--31},
  year={2023},
  organization={IEEE}
}
```

```bibtex
@inproceedings{pascarella2017,
  title={Classifying code comments in Java open-source software systems},
  author={Pascarella, Luca and Bacchelli, Alberto},
  booktitle={2017 IEEE/ACM 14th International Conference on Mining Software Repositories (MSR)},
  year={2017},
  organization={IEEE}
}
```
```bibtex
@article{rani2021,
  title={How to identify class comment types? A multi-language approach for class comment classification},
  author={Rani, Pooja and Panichella, Sebastiano and Leuenberger, Manuel and Di Sorbo, Andrea and Nierstrasz, Oscar},
  journal={Journal of systems and software},
  volume={181},
  pages={111047},
  year={2021},
  publisher={Elsevier}
}
```
```bibtex
@inproceedings{nlbse2026,
  author={Moritz Mock and Rani, Pooja},
  title={The NLBSE'25 Tool Competition},
  booktitle={Proceedings of The 5th International Workshop on Natural Language-based Software Engineering (NLBSE'25)},
  year={2025}
}
```
