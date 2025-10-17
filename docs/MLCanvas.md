# Code Comment Classification - MLCanvas Nygaard

> *Designed for*: Giuseppe Colavito
> 
> *Designed by*: Nygaard
> 
> *Date*: 14/10/2025
> 
> *Iteration*: 2

## VALUE PROPOSITION

## VALUE PROPOSITION

The ML system aims to enhance code comprehension for software developers, development teams, and organizations maintaining large-scale Java, Python, and Pharo codebases. Primary end-users include professional developers, open-source maintainers, technical writers, and code reviewers. 

Users struggle to navigate documentation within extensive codebases where critical information becomes buried in verbose comments. The system enables instant location of specific documentation types, reducing search time and improving debugging efficiency.

## PREDICTION TASK

The ML system implements a multi-label text classification task for code comment sentences from software documentation. Three models process class-level comments from Java, Python, and Pharo, classifying sentences into language-specific categories representing different information types.

Java has 7 categories, Python has 5 categories, and Pharo has 6 categories. Each sentence can belong to multiple categories simultaneously, reflecting the multi-faceted nature of software documentation. The dataset contains 9,361 sentences with 487 multi-label instances across 18 distinct categories.

## DECISIONS

The system enhances code accessibility by automatically structuring comments into well-defined categories. By categorizing comments into specific information types, developers can quickly locate relevant documentation without manually parsing verbose blocks. This reduces cognitive load, accelerates knowledge transfer, and improves team collaboration.

## IMPACT SIMULATION

Models deploy after satisfying competition thresholds balancing classification effectiveness, inference runtime, and computational efficiency. Evaluation uses held-out test sets with repeated inference runs to measure average performance.

Performance quantification employs per-category F1 scores aggregated with efficiency penalties. Solutions exceeding runtime or resource thresholds receive penalties but remain eligible. The competition requires a single model architecture per language, preventing category-specific optimization that could bias performance.

## MAKING PREDICTIONS

The system operates in response to developer queries during code exploration. When programmers seek specific documentation types, the system provides targeted access to classified comment information.

Real-time predictions occur when developers interact with code through web interfaces, requiring immediate responses. Batch predictions activate during comprehensive repository analysis or scheduled scans where processing time is less constrained. The inference pipeline encompasses text preprocessing, feature extraction, and model classification.

## DATA COLLECTION

Data collection follows the NLBSE'26 competition protocol with a fixed dataset of 9,361 manually labeled sentences from 20 open-source projects, including 6,595 Java, 1,108 Pharo, and 1,658 Python sentences. Expert annotators applied language-specific taxonomies with inter-annotator validation. No external data sources are permitted, and the dataset exhibits natural class imbalance.

## DATA SOURCES

The dataset resides on HuggingFace Hub at NLBSE/nlbse26-code-comment-classification with six splits providing train/test data per language. Each row contains class, comment_sentence, partition, combo, and labels columns. Participants can extract additional features like class complexity metrics and structural information, derived solely from provided class names and original repositories.

## BUILDING MODELS

The system comprises three multi-label classifiers, one per programming language. Each model implements a single ML/DL architecture applied uniformly across all categories within its language, enabling language-specific optimization while maintaining consistency.

Development includes exploratory data analysis, baseline replication, architecture experimentation with transformers and classical ML methods, and hyperparameter optimization. Experiments balance classification performance against runtime and computational constraints.

## FEATURES

Input representations combine comment text embeddings, class name features, and optional code context to capture comprehensive semantic understanding. Comment text undergoes transformation into dense vector representations encoding semantic meaning and linguistic patterns characteristic of software documentation across Java, Python, and Pharo. Class names provide contextual information linking comments to code implementations. Following the baseline approach, class names concatenate with comment text using delimiter tokens, enabling models to learn associations between class identifiers and documentation patterns.

## MONITORING

The system evaluation employs metrics quantifying technical performance and practical impact. Usage analytics track category-filtered search frequency, active user sessions, and most queried documentation types, revealing which information categories prove most valuable to developers. System reliability monitoring covers API uptime, error rates, and response times to ensure consistent service quality. Reports aggregate these metrics, enabling data-driven decisions about system improvements and updates.
