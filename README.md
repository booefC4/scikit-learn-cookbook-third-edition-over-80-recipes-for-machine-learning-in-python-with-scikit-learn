# scikit-learn Cookbook — Third Edition

> Code reproduction and theoretical explanations for all 13 chapters of **scikit-learn Cookbook (Third Edition)** by John Sukup (Packt, 2025). Based on scikit-learn v1.5.

---

## Repository Structure

Each chapter is contained in a standalone Jupyter Notebook (`.ipynb`) with:
- **Summary** of the chapter
- **Theoretical explanations** of key ML concepts
- **Reproduced code** from the book with comments
- **Hands-on exercises**

---

## Chapter Overview

### Chapter 1 — Common Conventions and API Elements of scikit-learn
Introduces scikit-learn's design philosophy and core API. Covers estimators (`fit`, `predict`), transformers (`transform`), custom estimators, Pipelines, hyperparameter search methods, and best practices for using the API consistently across all models.

### Chapter 2 — Pre-Model Workflow and Data Preprocessing
Covers the essential preprocessing steps before modeling. Topics include handling missing values (`SimpleImputer`, `KNNImputer`, `IterativeImputer`), feature scaling (`StandardScaler`, `MinMaxScaler`, `Normalizer`), encoding categorical variables (`OrdinalEncoder`, `OneHotEncoder`), feature engineering with `PolynomialFeatures`, and building end-to-end preprocessing pipelines with `ColumnTransformer`.

### Chapter 3 — Dimensionality Reduction Techniques
Explores techniques to reduce the number of features while preserving the most information. Covers PCA (unsupervised variance maximization), LDA (supervised class-separability maximization), and t-SNE (non-linear visualization). Includes guidance on selecting the right number of components and comparing their impact on model performance.

### Chapter 4 — Building Models with Distance Metrics and Nearest Neighbors
Covers K-Nearest Neighbors (KNN) for both classification and regression. Explores distance metrics (Euclidean, Manhattan, Chebyshev, Minkowski), the bias-variance tradeoff in KNN (effect of k), hyperparameter tuning with GridSearchCV, and model evaluation with confusion matrices and classification reports.

### Chapter 5 — Linear Models and Regularization
Introduces linear regression and regularization techniques to prevent overfitting. Covers Ridge (L2), Lasso (L1), and ElasticNet regression, with automatic hyperparameter selection via `RidgeCV`, `LassoCV`, and `ElasticNetCV`. Demonstrates how Lasso achieves sparse solutions (feature selection) and how to visualize coefficient shrinkage.

### Chapter 6 — Advanced Logistic Regression and Extensions
Deep-dives into logistic regression for binary and multiclass classification. Covers the effect of regularization (C parameter), One-vs-Rest vs Multinomial strategies, multilabel classification with `MultiOutputClassifier`, and evaluation using ROC curves, AUC-ROC, and classification reports.

### Chapter 7 — Support Vector Machines and Kernel Methods
Covers SVMs for classification, exploring how the kernel trick allows SVMs to handle non-linear data. Topics include linear, RBF, polynomial, and sigmoid kernels; C and gamma hyperparameters; GridSearchCV for SVM tuning; SVM behavior in high-dimensional spaces; and evaluation with `SVC(probability=True)` for ROC curves.

### Chapter 8 — Tree-Based Algorithms and Ensemble Methods
Explores decision trees and how ensemble methods overcome their tendency to overfit. Covers Random Forest (bagging), Gradient Boosting, and Bagging. Includes feature importance analysis, OOB score, hyperparameter tuning, and a head-to-head comparison of all ensemble methods on real datasets.

### Chapter 9 — Text Processing and Multiclass Classification
Introduces the NLP preprocessing pipeline for ML. Covers tokenization, stop word removal, `CountVectorizer` (Bag of Words), `TfidfVectorizer`, n-gram features, and building text classifiers using Naive Bayes, Logistic Regression, and LinearSVC. Uses the 20 Newsgroups dataset for multiclass text classification.

### Chapter 10 — Clustering Techniques
Covers unsupervised learning for grouping similar data points. Topics include K-Means (with elbow method and silhouette analysis), hierarchical clustering with dendrograms, DBSCAN for arbitrary-shaped clusters and noise detection, Gaussian Mixture Models, and cluster evaluation metrics (Silhouette Score, Davies-Bouldin Index, Adjusted Rand Index).

### Chapter 11 — Novelty and Outlier Detection
Covers anomaly detection with Isolation Forest, One-Class SVM, Local Outlier Factor (LOF), and Elliptic Envelope. Explains the difference between outlier detection (training data may contain anomalies) and novelty detection (training on clean data). Includes a visual and quantitative comparison of all methods.

### Chapter 12 — Cross-Validation and Model Evaluation Techniques
Covers robust model evaluation strategies including K-Fold, Stratified K-Fold, Leave-One-Out, Repeated Stratified K-Fold, and TimeSeriesSplit. Demonstrates multi-metric evaluation with `cross_validate`, learning curves (bias-variance diagnosis), and validation curves (hyperparameter sensitivity analysis).

### Chapter 13 — Deploying scikit-learn Models in Production
Covers the full deployment lifecycle: saving and loading models with `joblib`, model versioning with metadata, building a production-ready inference wrapper class with input validation, batch prediction, data drift detection using the KS test, and a Flask REST API template for serving predictions.

---

## Setup

### Requirements
```
scikit-learn>=1.5
numpy
pandas
matplotlib
scipy
flask  # for chapter 13 API
```

### Installation
```bash
git clone https://github.com/YOUR_USERNAME/scikit-learn-Cookbook-Third-Edition
cd scikit-learn-Cookbook-Third-Edition
pip install -r requirements.txt
jupyter notebook
```

### requirements.txt
```
scikit-learn>=1.5
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
scipy>=1.11
flask>=3.0
jupyter>=1.0
```

---

## Reference
- **Book**: scikit-learn Cookbook, Third Edition by John Sukup (Packt, 2025)
- **scikit-learn docs**: https://scikit-learn.org/stable/
- **Publisher's GitHub**: https://github.com/PacktPublishing/scikit-learn-Cookbook-Third-Edition
