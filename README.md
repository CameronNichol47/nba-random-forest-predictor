# Decision Tree Classifier From Scratch

This project implements a Decision Tree classifier from scratch in Python using NumPy. The model is tested on the Breast Cancer dataset from scikit-learn.

## Project Overview

A Decision Tree is a supervised machine learning algorithm that makes predictions by recursively splitting data based on feature values. Each split asks a question such as:

```text
Is feature <= threshold?
```

The tree continues splitting until a stopping condition is met, at which point a leaf node is created containing the most common class label.

## Features

- Decision Tree implementation from scratch
- Entropy-based splitting
- Information Gain calculation
- Recursive tree construction
- Leaf node prediction
- Train/Test evaluation
- Accuracy scoring
- Adjustable maximum tree depth
- Configurable minimum samples per split

## How It Works

### Training

The dataset is split into training and testing sets:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1234
)
```

The tree is then trained:

```python
clf.fit(X_train, y_train)
```

During training, the model:

1. Calculates entropy of the current node
2. Searches for the best feature and threshold
3. Computes information gain for each possible split
4. Selects the split with the highest information gain
5. Recursively grows the left and right subtrees
6. Creates leaf nodes when stopping conditions are met

### Prediction

After training, predictions are made on unseen data:

```python
y_pred = clf.predict(X_test)
```

Each sample traverses the tree from the root node to a leaf node, where the final prediction is returned.

### Evaluation

Accuracy is calculated using:

```python
acc = accuracy(y_test, y_pred)
```

which measures the percentage of correctly classified samples.

## Dataset

This project uses the Breast Cancer dataset included with scikit-learn:

```python
from sklearn import datasets

data = datasets.load_breast_cancer()
```

The dataset contains:

- 569 samples
- 30 numerical features
- Binary classification labels

## Project Structure

```text
decision_tree.py
├── Node Class
├── Entropy Function
├── DecisionTree Class
│   ├── fit()
│   ├── _grow_tree()
│   ├── _best_criteria()
│   ├── _information_gain()
│   ├── _split()
│   ├── predict()
│   └── _traverse_tree()

decision_tree_test.py
├── Load Dataset
├── Train/Test Split
├── Train Model
├── Generate Predictions
└── Calculate Accuracy
```

## Requirements

Install dependencies:

```bash
pip install numpy scikit-learn
```

## Running the Project

```bash
python decision_tree_test.py
```

Example output:

```text
Accuracy: 0.92
```

Accuracy may vary slightly because random feature selection is used during training.

## Machine Learning Concepts Used

- Supervised Learning
- Classification
- Decision Trees
- Entropy
- Information Gain
- Recursive Algorithms
- Train/Test Split
- Model Evaluation
- Overfitting Prevention

## What I Learned

This project helped me understand how Decision Trees work internally by implementing:

- Tree node structures
- Recursive tree growth
- Entropy calculations
- Information gain optimization
- Tree traversal for predictions
- Model evaluation using unseen test data

Rather than relying on a machine learning library, this project builds the core Decision Tree algorithm from scratch to demonstrate the underlying mechanics of the model.

## Future Improvements

- Random Forest implementation
- Tree visualization
- Confusion Matrix
- Precision, Recall, and F1 Score
- Feature importance analysis
- Comparison with scikit-learn's DecisionTreeClassifier