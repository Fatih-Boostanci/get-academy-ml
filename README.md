# Machine Learning Mini Project 

## Get Academy

## GitHub Repository:

You can access all the course materials, Python notebooks, datasets, and additional resources through our GitHub repository:

https://github.com/Fatih-Boostanci/get-academy-ml

Please bookmark this link. I will update the repository regularly as we progress through the lessons.

You can view and download the materials directly from GitHub.

## Project Overview

This beginner-friendly project predicts whether a student will **Pass** or **Fail** using a **Decision Tree Classifier**. 

The project has two parts that use the same dataset (`student_pass_fail.csv`):

| Part | Topic | Document |
|---|---|---|
| 1 | Data Analysis with Python (NumPy & Pandas) | [Data_Analysis_with_Python__final.md](Data_Analysis_with_Python__final.md) |
| 2 | Supervised Learning with Decision Trees | [ML_Decision-Trees-final.md](ML_Decision-Trees.md) |

## Part 1 — Data Analysis with Python

A short crash course on the two core data libraries:

- **NumPy:** fast numerical computing with `ndarray`. Covers creating arrays, `shape`, `size`, `dtype`, array-generating functions (`arange`, `zeros`, `ones`), indexing, boolean masks and basic statistics (mean, std, min, max).
- **Pandas:** data analysis with `DataFrame` and `Series`. Covers reading CSV files, exploring data (`head`, `info`, `describe`, `value_counts`), selecting data with brackets, `loc` and `iloc`, and saving with `to_csv` / `to_excel`.

## Part 2 — Machine Learning with Decision Trees

- **ML basics:** AI vs. Machine Learning vs. Deep Learning, supervised vs. unsupervised learning, classification vs. regression, and the ML workflow.
- **Decision Tree:** a sequence of if/else questions that ends in a prediction (root, branch, internal node, leaf, max depth).
- **Hands-on:** encode the target, split the data, train a `DecisionTreeClassifier`, and evaluate it.

![Decision tree with labels: root, branch, internal node, leaf and max depth](images/decision-tree-anatomy.jpg)

## Machine Learning Details

| Item | Value |
|---|---|
| Machine Learning Type | Supervised Learning |
| Problem Type | Binary Classification |
| Algorithm | Decision Tree Classifier |
| Target | `Result` (`Pass` = 1, `Fail` = 0) |

## Dataset

160 synthetic student records (96 Pass, 64 Fail) with these features:

- `Study_Hours_Per_Day`
- `Attendance_Percent`
- `Assignment_Score`
- `Previous_Exam_Score`

This is a learning dataset. A real student-risk system would require validated data, privacy safeguards, fairness checks and human oversight.


## Installation & Run

Use SETUP.md file to follow required installation steps

## Practical Exercises

1. Compare different `max_depth` values and watch for overfitting.
2. Compare `gini` and `entropy`.
3. Compare Decision Tree with Logistic Regression and Random Forest.
4. Visualize the tree and generate class probabilities.


## Future Enhancements

Random Forest, cross-validation, hyperparameter tuning, ROC-AUC, SHAP explainability, Streamlit deployment.




