# Supervised Learning with Scikit-Learn

![Artificial Intelligence, Machine Learning and Deep Learning shown as nested circles](images/ai-ml-dl-venn-diagram.png)

*Artificial Intelligence is the broadest field (all technologies that enable computers to mimic human intelligence). Machine Learning is a subset where machines improve at given tasks with experience. Deep Learning is a subset of ML that learns data representations rather than relying on task-specific algorithms.*

---

## What is AI and Machine Learning?

**AI is a huge set of tools for making computers behave intelligently.** Today, when people refer to AI, they are most likely referring to machine learning. Yet AI comprises several sub-fields, including robotics and machine learning.

**Machine Learning (ML) is the most prevalent subset of AI. What can ML do?**

- **Predict future events** (Will it rain tomorrow? Yes! (75% probability))
- **Infer the causes of events and behaviors** (Why does it rain?)
- **Infer patterns** (What are the different types of weather conditions?)

These tasks can work together, because inferences help make predictions; however, they require different types of ML.

---

## How does ML work?

**ML works through an interdisciplinary mix of statistics and computer science. ML is able to learn without being explicitly programmed. ML can learn patterns from existing data and apply them to new data. For ML to be successful, it needs high-quality data.** ML can process archived emails to learn what spam looks like on its own. Then, using what it learned, it can detect spam in new emails.

**What is ML in practice? It's models. An ML model is a statistical representation of a real-world process based on data.** A process is modeled using data.

**We can enter new inputs into a model to get an outcome. The output can even be the probability of an outcome, for example, the probability that a tweet is fake.**

![A tweet goes into a model, which outputs the probability that it is fake](images/ml-model-tweet-example.png)

---

## Types of Machine Learning

![Three types of machine learning: reinforcement, supervised and unsupervised learning](images/three-types-of-ml.png)

The three types of machine learning are **reinforcement learning**, **supervised learning** and **unsupervised learning**. The main difference between supervised and unsupervised learning lies in their **training data**.

![Supervised learning (with supervisors and clipboards) versus unsupervised learning (no guidance), illustrated with chess boards in a park](images/supervised-vs-unsupervised-chess.jpg)

### Supervised learning

In supervised learning, the training data comes with **ground-truth labels** to learn from. In the example below, every object is labeled as a *chair* or *not a chair*, and the model must decide whether a new object (the animal on the right) is a chair.

![Supervised learning example: objects labeled "chair" and "not a chair", with one unlabeled new object](images/supervised-labeled-example.png)

### Unsupervised learning

"Unsupervised" means that the training data has **no ground-truth labels** to learn from. The model only sees the objects and has to find structure on its own.

![Unsupervised learning example: the same objects with no labels](images/unsupervised-no-labels-example.png)

### Taxonomy of machine learning

![Machine learning taxonomy: supervised learning (classification, regression) and unsupervised learning (clustering, association, anomaly detection)](images/ml-taxonomy.png)

- **Supervised learning**
  - Classification
  - Regression
- **Unsupervised learning**
  - Clustering
  - Association
  - Anomaly detection

### Classification

**Classification = assigning a category.**

![Classification examples: customer churn, cancerous mole, wine type, flower type](images/classification-examples.png)

### Regression

**Regression = assigning a continuous variable.**

![Regression examples: stock value, exoplanet mass, adult height](images/regression-examples.png)

---

## Machine Learning Workflow

![Machine learning workflow: extract features, split dataset, train model, evaluate](images/ml-workflow.png)

1. **Extract features** from the raw data
2. **Split** the dataset into a train dataset and a test dataset
3. **Train** the model on the train dataset
4. **Evaluate** the model on the test dataset

---

# Machine Learning with Tree-Based Models in Python

## Classification and Regression Trees

### Decision Tree for Classification

**You'll work with the Student_Pass_or_Failed dataset. You'll predict whether a student passed or failed based on some features.**

**The dataset is split into 80% train and 20% test. The feature matrices are assigned to `X_train` and `X_test`, while the arrays of labels are assigned to `y_train` and `y_test`, where class `1` corresponds to a *pass* and class `0` corresponds to a *fail*. To obtain reproducible results, we also define a variable called `SEED`.**

### Decision-tree diagram

A decision tree is a sequence of **if/else questions** about individual features. Each question splits the data into two groups, and the process repeats until a prediction can be made.

![Decision-tree diagram: attendance_percent <= 75%, study_hours <= 5, previous_exam_score <= 50, with pass/fail counts in the leaves](images/decision-tree-diagram.jpg)

### Prediction and tree terminology

![Decision tree with labels: root, branch, internal node, leaf and max depth](images/decision-tree-anatomy.jpg)

- **Root:** the node at the top of the tree, where the first question is asked (`attendance_percent <= 75%`)
- **Branch:** the connection between two nodes (`True` / `False` outcome of a question)
- **Internal node:** a node that asks a further question (`study_hours <= 5`, `previous_exam_score <= 50`)
- **Leaf:** a node with no further questions; it holds the final prediction (for example, `12 pass, 85 fail → Predict: fail`)
- **Max depth:** the number of levels between the root and the deepest leaf (here: **2**)

---

## Import libraries

```python
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
```

## Load the dataset

```python
student_df = pd.read_csv("student_pass_fail.csv")
student_df.head()
```

```text
   Study_Hours_Per_Day  Attendance_Percent  Assignment_Score  \
0                 7.97               59.85             94.56   
1                 4.95               96.22             66.26   
2                 8.73               65.36             56.34   
3                 7.28               56.68             69.80   
4                 1.85               79.97             90.16   

   Previous_Exam_Score Result  
0                59.53   Pass  
1                48.06   Pass  
2                70.30   Pass  
3                54.02   Pass  
4                37.16   Fail  
```

```python
student_df.info()
```

```text
<class 'pandas.DataFrame'>
RangeIndex: 160 entries, 0 to 159
Data columns (total 5 columns):
 #   Column               Non-Null Count  Dtype  
---  ------               --------------  -----  
 0   Study_Hours_Per_Day  160 non-null    float64
 1   Attendance_Percent   160 non-null    float64
 2   Assignment_Score     160 non-null    float64
 3   Previous_Exam_Score  160 non-null    float64
 4   Result               160 non-null    str    
dtypes: float64(4), str(1)
memory usage: 6.4 KB
```

### About the dataset

The dataset is designed for predicting whether a student will **pass or fail** an exam based on the number of study hours per day, the student's attendance percentage, their assignment scores and their scores in the previous exam. This is a perfect dataset for those learning about **binary classification**.

**Features:**

| Column | Type | Description |
|---|---|---|
| `Study_Hours_Per_Day` | numeric | Average hours the student spends studying per day |
| `Attendance_Percent` | numeric | Percentage of classes attended (`0` to `100`) |
| `Assignment_Score` | numeric | Score on coursework/assignments |
| `Previous_Exam_Score` | numeric | Score from an earlier exam |
| `Result` | categorical | The target variable: `Pass` or `Fail` in the current exam |

**Dataset size:** the dataset consists of data for **160 students**, ensuring a diverse range of study patterns and previous exam performances.

```python
student_df.shape
```

```text
(160, 5)
```

```python
student_df.Result.value_counts()
```

```text
Result
Pass    96
Fail    64
Name: count, dtype: int64
```

## Encode the target variable

The target `Result` is converted to numbers: `Pass` → `1` and `Fail` → `0`.

```python
student_df["Result"] = np.where(student_df["Result"] == "Pass", 1, 0)

# alternative:
# student_df["Result"] = student_df["Result"].map({"Pass": 1, "Fail": 0})
```

```python
student_df.Result.value_counts()
```

```text
Result
1    96
0    64
Name: count, dtype: int64
```

## Features and target

```python
X = student_df.drop("Result", axis=1)
# or, explicitly:
# X = student_df[["Study_Hours_Per_Day", "Attendance_Percent", "Assignment_Score", "Previous_Exam_Score"]]

y = student_df["Result"]
```

## Train/test split

![Flow: split data into training and test sets, fit the classifier on the training set, calculate accuracy using the test set](images/train-test-split-flow.png)

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

> `stratify=y` keeps the same Pass/Fail proportions in both the train and test sets.

---

## Exercise: Train your first classification tree

**Instructions:**

- Import `DecisionTreeClassifier` from `sklearn.tree`.
- Instantiate a `DecisionTreeClassifier` named `dt` with a `max_depth` equal to `6`.
- Fit `dt` to the training set.
- Predict the test set labels and assign the result to `y_pred`.

**Hint:**

- To set the maximum depth of the tree to 6, set `max_depth` to 6.
- Make sure you fit `dt` to the training set using the `.fit()` method.
- Call `.predict()` on the test set to predict test set labels.

**Solution:**

```python
# Import DecisionTreeClassifier from sklearn.tree
from sklearn.tree import DecisionTreeClassifier
```

```python
# Instantiate a DecisionTreeClassifier 'dt' with criterion "gini" (default) or "entropy"
# and a maximum depth of 6
dt = DecisionTreeClassifier(criterion="entropy", max_depth=6, random_state=42)
```

```python
# Fit dt to the training set
dt.fit(X_train, y_train)
```

```text
DecisionTreeClassifier(criterion='entropy', max_depth=6, random_state=42)
```

```python
# Predict test set labels
y_pred = dt.predict(X_test)
print(y_pred[0:5])
```

```text
[1 1 0 0 0]
```

**Note:**

**You've just trained your first classification tree! You can see the first five predictions made by the fitted tree on the test set above. In the next exercise, you'll evaluate the tree's performance on the entire test set.**

---

## Exercise: Evaluate the classification tree

**Now that you've fit your first classification tree, it's time to evaluate its performance on the test set. You'll do so using the accuracy metric, which corresponds to the fraction of correct predictions made on the test set.**

**The trained model `dt` from the previous exercise is loaded in your notebook along with the test set features matrix `X_test` and the array of labels `y_test`.**

**Instructions:**

- Import the function `accuracy_score` from `sklearn.metrics`.
- Predict the test set labels and assign the obtained array to `y_pred`.
- Evaluate the test set accuracy score of `dt` by calling `accuracy_score()` and assign the value to `acc`.

**Hint:**

- Call `.predict()` on the test set to predict test set labels.
- To evaluate the test set accuracy, pass the test set labels and the predicted labels to `accuracy_score()`.

### Classification metrics

![Table of classification metrics: accuracy, precision, recall/sensitivity, specificity and F1 score with their formulas and interpretations](images/evaluation-metrics-table.png)

| Metric | Formula | Interpretation |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Overall performance of the model |
| Precision | TP / (TP + FP) | How accurate the positive predictions are |
| Recall (Sensitivity) | TP / (TP + FN) | Coverage of the actual positive sample |
| Specificity | TN / (TN + FP) | Coverage of the actual negative sample |
| F1 score | 2TP / (2TP + FP + FN) | Hybrid metric, useful for unbalanced classes |

**Solution:**

```python
# Import accuracy_score, confusion_matrix and classification_report
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
```

```python
# Predict test set labels
y_pred = dt.predict(X_test)
```

```python
# Compute test set metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("-----------------------------------------------------------------------")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
print("-----------------------------------------------------------------------")
print(classification_report(y_test, y_pred))
```

```text
Accuracy: 0.84375
-----------------------------------------------------------------------
[[12  1]
 [ 4 15]]
-----------------------------------------------------------------------
              precision    recall  f1-score   support

           0       0.75      0.92      0.83        13
           1       0.94      0.79      0.86        19

    accuracy                           0.84        32
   macro avg       0.84      0.86      0.84        32
weighted avg       0.86      0.84      0.85        32
```

### Reading the results

- The decision tree (`max_depth=6`, `criterion="entropy"`) reaches an **accuracy of 84.4%** on the 32 test students.
- In the confusion matrix, rows are the actual classes (`0` = Fail, `1` = Pass) and columns are the predicted classes:

|  | Predicted Fail (0) | Predicted Pass (1) |
|---|---|---|
| **Actual Fail (0)** | 12 (TN) | 1 (FP) |
| **Actual Pass (1)** | 4 (FN) | 15 (TP) |
