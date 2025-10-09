# Code Comment Classification - MLCanvas Nygaard

## VALUE PROPOSITION

The ML system aims to code comprehension for software developers, development teams, and organizations maintaining large-scale Java, Python, and Pharo codebases. The primary end-users include professional developers in enterprise environments, open-source maintainers, technical writers, and code reviewers.

Users struggle to navigate documentation within extensive codebases where critical information becomes buried in verbose comment blocks. The system enables instant location of specific documentation types without reading entire comments. This reduces search time from minutes to seconds and improves debugging efficiency.

## PREDICTION TASK

The ML system will implement a multi-label text classification task focused on code comment sentences from software documentation. Three models will process class-level comment sentences from three programming languages, one for each: Java, Python, and Pharo. Each sentence will be classified into one or more categories representing different information types conveyed by the documentation.

Java has 7 categories including Summary, Ownership, Expand, Usage, Pointer, Deprecation, and Rational. Python requires classification into 5 categories: Usage, Parameters, Development Notes, Expand, and Summary. Pharo involves 6 categories: Key Implementation Points, Example, Responsibilities, Intent, Key Messages, and Collaborators.

Each sentence can belong to multiple categories simultaneously, reflecting the multi-faceted nature of software documentation. The dataset contains 9,361 total sentences with 487 instances exhibiting multi-label assignments across 18 distinct categories.

## DECISIONS

The system enhances code accessibility across development teams by automatically structuring comments into well-defined categories. When code is written by one developer, the classification system ensures that documentation is organized and readily comprehensible to other team members. By categorizing comments into specific information types, developers can quickly locate relevant documentation without manually parsing verbose comment blocks.

A developer encountering unfamiliar code can immediately identify usage examples, understand design rationale, or locate parameter descriptions through category-filtered navigation. This significantly reduces the cognitive load associated with code comprehension and accelerates knowledge transfer, ultimately improving team collaboration and reducing the time required to understand and modify existing codebases.

## IMPACT SIMULATION

Models deploy after satisfying competition thresholds balancing classification effectiveness (60% weight), inference runtime (20% weight), and GFLOPS (20% weight). Evaluation uses held-out test sets on Google Colab T4 instances with 10 repeated inference runs to measure average performance.

Performance quantification employs per-category precision and recall yielding F1 scores for each of 18 categories. The submission score formula aggregates average F1 with efficiency penalties. Solutions exceeding maximum runtime or GFLOPS thresholds receive penalties but remain eligible.

The competition requires a single model architecture per language, preventing category-specific optimization that could bias performance toward high-frequency categories.

## MAKING PREDICTIONS

The system operates in response to developer queries during code exploration activities. When a programmer examines code and seeks specific documentation types, the system provides targeted access to classified comment information based on the desired category.

Real-time predictions occur when developers interact directly with code through web interfaces, requiring immediate responses to maintain workflow continuity. Batch predictions activate during comprehensive repository analysis, documentation generation, or scheduled codebase scans where processing time is less constrained. The inference pipeline encompasses text preprocessing, feature extraction from comments and class names and model classification. All processing executes on standardized GPU infrastructure during evaluation to ensure consistent performance benchmarks across submissions.

## DATA COLLECTION

Data collection follows the NLBSE'26 competition protocol with a fixed dataset of 9,361 manually labeled sentences. The data comes from 1,733 class comments across 20 curated open-source projects. The distribution includes 6,595 Java sentences across 7 categories, 1,108 Pharo sentences across 6 categories, and 1,658 Python sentences across 5 categories.

Expert annotators applied language-specific category taxonomies, assigning multi-label classifications with inter-annotator agreement validation. Some sentences were truncated to include only semantically relevant portions conveying specific information types.

Per competition rules, no external data sources or additional annotations are permitted. Only comment text and associated class names are usable as information sources. The dataset exhibits natural class imbalance with common categories like "Summary" frequent and specialized ones like "Deprecation" rare.

## DATA SOURCES

The dataset resides on HuggingFace Hub at NLBSE/nlbse26-code-comment-classification with six splits providing train/test data per language. Each row contains five columns: class (source code class name), comment_sentence (comment text), partition (0 for train, 1 for test), combo (class name concatenated with sentence), and labels (binary vector indicating category membership).

The competition repository provides project_classes mappings enabling source code access. Participants can extract additional features like class complexity metrics, structural information, and method signatures. All features must derive solely from provided class names and original repositories without incorporating external knowledge bases.


## BUILDING MODELS

The system comprises three multi-label classifiers, one per programming language. Each model implements a single ML/DL architecture applied uniformly across all categories within its language. This enables language-specific optimization while maintaining architectural consistency.

Development includes exploratory data analysis, baseline replication, architecture experimentation with transformers and classical ML methods, hyperparameter optimization, and feature engineering. Experiments balance classification performance against runtime and GFLOPS constraints imposed by the scoring formula.

## FEATURES

Input representations combine comment text embeddings, class name features, and optional code context to capture comprehensive semantic understanding. Comment text undergoes transformation into dense vector representations that encode semantic meaning and linguistic patterns characteristic of software documentation. These embeddings capture the intent and technical terminology present across Java, Python, and Pharo comments.

Class names provide contextual information linking comments to code implementations. Following the baseline approach, class names concatenate with comment text using delimiter tokens, enabling models to learn associations between class identifiers and documentation patterns. Alternatively, separate encoding branches process class names independently, generating embeddings that combine with comment representations through attention mechanisms or feature concatenation.

## MONITORING

The system evaluation employs metrics quantifying technical performance and practical impact.

Developer satisfaction surveys measure perceived improvements in documentation accessibility and productivity. Usage analytics track category-filtered search frequency, revealing which information types prove most valuable. System reliability monitoring covers API uptime, error rates, and response times. The web application could also include a feedback mechanism allowing users to report inaccurate or low-quality predictions, supporting iterative refinement of the system. Monthly reports aggregate these metrics, enabling data-driven decisions about improvements and updates.
