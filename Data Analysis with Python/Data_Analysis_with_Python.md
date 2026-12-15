# Data Analysis with Python

## From raw numbers to real decisions: Python, NumPy, pandas and your first data story

NumPy is the core numerical computing package in Python, and its core type is `ndarray`. pandas uses `DataFrame`s and `Series` (columns of a DataFrame) with powerful SQL-like queries.

### By the end of this lesson you will be able to

1. **Explain** why data analysis sits at the heart of data-driven decisions (and of machine learning)
2. **Read** Python code, coming from C# or JavaScript
3. **Load, inspect, filter and summarise** a dataset with NumPy and pandas
4. **Turn numbers into charts** that tell a story

### Table of contents

1. [A 30-second experiment](#1-a-30-second-experiment)
2. [Why data analysis?](#2-why-data-analysis)
3. [Where does it fit in the machine learning process?](#3-where-does-it-fit-in-the-machine-learning-process)
4. [Python in a few minutes](#4-python-in-a-few-minutes-for-c-and-javascript-developers)
5. [NumPy](#5-numpy)
6. [pandas](#6-pandas)
7. [Data analysis in action](#7-data-analysis-in-action)
8. [Recap and cheat-sheet](#8-recap-and-cheat-sheet)

---

## 1. A 30-second experiment

> **Can we tell which students will pass an exam, *before* the exam?**

We have a table of **160 students** (synthetic data, made up for teaching). For each student we know four numbers and the final result:

| Column | Meaning |
|---|---|
| `Study_Hours_Per_Day` | average hours of study per day |
| `Attendance_Percent` | percentage of classes attended |
| `Assignment_Score` | score on coursework |
| `Previous_Exam_Score` | score on an earlier exam |
| `Result` | **Pass** or **Fail** |

> **Ask the room:** Which of the four columns do you think matters *most*? Keep your guess in mind. We will check it at the end.

```python
import pandas as pd
import matplotlib.pyplot as plt

students = pd.read_csv("student_pass_fail.csv")                    # load the table
averages = students.groupby("Result").mean(numeric_only=True)      # average of each column, per group
overall = students.mean(numeric_only=True)                         # average of everybody

gap = (averages / overall - 1) * 100                               # how far is each group from the overall average (%)
gap.T[["Pass", "Fail"]].plot(kind="barh", color=["tab:green", "tab:red"], figsize=(8, 4))
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("% difference from the overall average")
plt.title("What is different about students who pass?")
plt.show()
```

![Pass vs Fail: difference from the overall average](images/01_pass_fail_gap.png)

Ten lines of code turned **160 rows of numbers** into **one picture with an answer**. In this lesson we take it apart piece by piece.

---

## 2. Why data analysis?

> *"In God we trust. All others must bring data."* (often attributed to W. Edwards Deming)

There are three ways to decide:

1. **Gut feeling:** fast, but often wrong in ways we never notice
2. **The loudest opinion in the room:** the famous *HiPPO* (Highest Paid Person's Opinion)
3. **Evidence from data:** slower to set up, but it can be checked, repeated and improved

Data-driven decision making is a **loop**, not a one-off:

![Decision loop](images/decision_loop.png)

Data analysis is the step that turns a pile of numbers into an *insight* somebody can act on.

| Superpower | What it means |
|---|---|
| **See** | Find patterns nobody could spot by reading 160 rows |
| **Question** | Test assumptions ("surely more study hours means passing?") |
| **Prove** | Replace "I think" with "the data shows" |

> **Garbage in, garbage out.** The cleverest algorithm cannot rescue bad or misunderstood data.

---

## 3. Where does it fit in the machine learning process?

![Machine learning pipeline](images/ml_pipeline.png)

| # | Stage | Role of data analysis |
|---|---|---|
| 1 | **Define the problem** | Which question are we answering? |
| 2 | **Collect data** | What data exists? Is it enough? |
| 3 | **Explore & clean** | Missing values, duplicates, outliers, class balance |
| 4 | **Prepare features** | Which columns carry signal? Which are noise? |
| 5 | **Train model** | The algorithm learns patterns from the data |
| 6 | **Evaluate** | Where does the model fail? |
| 7 | **Deploy & monitor** | Does real-world data still look like the training data? |

In ML language, `Result` is the **target** (what we want to predict) and the other four columns are the **features** (the clues). Today we stay in stages 2 to 4.

---

## 4. Python in a few minutes (for C# and JavaScript developers)

| | Python | JavaScript | C# |
|---|---|---|---|
| **Declare a variable** | `x = 5` | `let x = 5;` | `var x = 5;` |
| **Code blocks** | **indentation** after a `:` | `{ }` | `{ }` |
| **"Nothing"** | `None` | `null` / `undefined` | `null` |
| **Booleans** | `True` / `False` | `true` / `false` | `true` / `false` |
| **Logic operators** | `and`, `or`, `not` | `&&`, `\|\|`, `!` | `&&`, `\|\|`, `!` |
| **String interpolation** | `f"Hi {name}"` | `` `Hi ${name}` `` | `$"Hi {name}"` |
| **List / array** | `[1, 2, 3]` | `Array` | `List<T>` |
| **Key-value** | `{"a": 1}` | object / `Map` | `Dictionary<K,V>` |
| **Loop** | `for x in items:` | `for (const x of items)` | `foreach (var x in items)` |
| **Comment** | `# comment` | `// comment` | `// comment` |

### Variables, f-strings and indentation

```python
name = "Ada"
hours = 7.5
is_passing = True          # capital T!
nothing = None             # null / undefined

print(f"{name} studies {hours} hours a day")      # f-string

# The colon opens a block, the INDENTATION defines it. There are no braces.
if hours >= 6:
    print("Hard worker!")
elif hours >= 3:
    print("Decent")
else:
    print("Needs coffee")
```

### Lists, dictionaries, loops and comprehensions

```python
scores = [72, 85, 90, 64]                       # list  ~  JS array / C# List<int>
student = {"name": "Ada", "scores": scores}     # dict  ~  JS object / C# Dictionary

for s in scores:                                # iterate values directly
    print(s)

passed  = [s for s in scores if s >= 70]        # JS: filter   C#: Where
doubled = [s * 2 for s in scores]               # JS: map      C#: Select
print(passed, doubled)

# Slicing and negative indexes
print(scores[-1])      # last element
print(scores[1:3])     # elements 1 and 2  (the end is NOT included)
```

### The Python data stack

![The Python data stack](images/python_stack.png)

- **NumPy** gives us fast arrays: the foundation.
- **pandas** gives us labelled tables on top of NumPy arrays.
- **Matplotlib** draws the charts.

---

## 5. NumPy

![NumPy](images/numpy_intro.jpeg)

NumPy (*Numerical Python*) provides fast mathematical computation on arrays and matrices. It is implemented in C and Fortran, so vectorized calculations are very fast.

```python
import numpy as np
```

### Why NumPy? A one-second race

```python
import time

n = 1_000_000
py_list = list(range(n))
np_array = np.arange(n, dtype=np.int64)

start = time.perf_counter()
total_py = sum(x * x for x in py_list)               # plain Python loop
t_python = time.perf_counter() - start

start = time.perf_counter()
total_np = int((np_array * np_array).sum())          # NumPy: NO loop in our code
t_numpy = time.perf_counter() - start

print(f"Pure Python : {t_python * 1000:8.1f} ms")
print(f"NumPy       : {t_numpy * 1000:8.1f} ms")
print(f"NumPy was about {t_python / t_numpy:.0f}x faster   (same answer: {total_py == total_np})")
```

Why? **Vectorization** (the operation is applied to every element at once, in compiled C code) and **same-type, tight memory** (every element of an `ndarray` has the same `dtype`).

### Creating arrays

```python
v = np.array([1, 2, 3, 4])               # a vector, from a Python list
M = np.array([[1, 2], [3, 4]])           # a matrix, from a nested list

type(v), type(M)                         # both are numpy.ndarray
v.shape, M.shape                         # (4,) and (2, 2)
M.size                                   # number of elements
M.dtype                                  # data type of the elements
```

```python
x = np.arange(-1, 1, 0.1)                # start, stop (not included), step
y = np.arange(0, 10, 1)
z = np.arange(0, 10, 1, dtype=float)     # specify the dtype

np.zeros((3, 3))
np.ones((3, 3))
np.ones((3, 3), dtype=int)
```

### Indexing

```python
v[0]               # first element of a vector
M[1, 1]            # row 1, column 1 of a matrix
M[1]               # the whole row 1

M[0, 0] = -1       # assign a new value
```

### Fancy indexing and boolean masks

```python
A = np.array([2, 4, 6, 8, 10, 12])
row_indices = [1, 2, 3]
A[row_indices]                              # select by a list of positions

B = np.array([n for n in range(5)])
row_mask = np.array([True, False, True, False, False])
B[row_mask]                                 # select by a boolean mask
```

```python
x = np.arange(0, 10, 0.5)

mask = (x >= 5) & (x % 1 == 0)              # at least 5 AND no decimal part
x[mask]
x[x > 5]                                    # the mask can be written inline
```

---

## 6. pandas

![pandas](images/pandas_intro.jpeg)

pandas is a library for data manipulation and analysis. It offers the `DataFrame`, handling of missing data, reshaping, label-based slicing, group-by operations and time-series functionality. Its performance-critical code paths are written in Cython or C.

### Import and read data

```python
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

df1 = pd.read_csv("student_pass_fail.csv", index_col=None, header=0)
df1.head()                                  # each row = one student, each column = one attribute
```

### What exactly is a DataFrame?

![DataFrame anatomy](images/dataframe_anatomy.png)

- A **DataFrame** is a table. A single **column** (or row) is a **Series**.
- Every row has a label in the **index** (by default `0, 1, 2, ...`).
- Underneath, the values are stored in **NumPy arrays**.

```python
print(type(df1))                                       # the whole table
print(type(df1["Result"]))                             # one column
print(type(df1["Study_Hours_Per_Day"].to_numpy()))     # the NumPy array underneath
```

### Using a column as the index

```python
df2 = pd.read_csv("student_pass_fail.csv", index_col=0, header=0)
df2.head()

print("Is the index unique?", df2.index.is_unique)
print("Duplicate index labels:", df2.index.duplicated().sum())
```

> `Study_Hours_Per_Day` is used as the index **only to practise `loc`**. A good index should be **unique**, such as a student ID.

### Five seconds to understand a table

```python
df1.describe()          # count, mean, std, min, quartiles, max
df1.info()              # columns, data types, non-missing counts
df1.dtypes              # data type of each column
df1.shape               # (rows, columns)
df1.Result.value_counts()
```

### `drop()`: removing columns

```python
df1.drop("Result")                        # KeyError! drop() looks at ROWS (axis=0) by default

features = df1.drop("Result", axis=1)     # the clues
target = df1["Result"]                    # what we want to understand
print(features.columns.tolist())
```

`drop()` returns a **new** DataFrame. The original is untouched. To keep the result, assign it:

```python
df3 = df2.drop("Assignment_Score", axis=1)
```

### Selecting data: `[ ]`, `.loc`, `.iloc`

| Method | Works on |
|---|---|
| `[ ]` and `.` | labels of **columns** |
| `.loc` | **labels** of index and columns |
| `.iloc` | integer **positions** of index and columns |

```python
# Brackets: column by header
df1["Result"]                                       # one column (Series)
df1[["Previous_Exam_Score", "Result"]]              # several columns (list inside brackets)

# Dot notation (only for simple column names)
df1.Result
```

```python
# loc: row by index label
df2.loc[7.97]                                       # one row
df2.loc[[7.97, 1.85]]                               # several rows
df2.loc[df2["Attendance_Percent"] >= 97]            # rows matching a condition
```

```python
# iloc: row (or column) by position
df1.iloc[0]                                         # first row
df1.iloc[[0, 3]]                                    # rows 0 and 3
df1.iloc[2:10]                                      # a slice (end NOT included)
df1.iloc[:, [0, 2]]                                 # all rows, columns 0 and 2
```

### Label or position? A tiny example

```python
mini = df1.head(5).copy()
mini.index = ["Ada", "Bjørn", "Chen", "Dilara", "Emre"]

print(mini.loc["Chen"])             # by LABEL
print(mini.iloc[2])                 # by POSITION (third row)

print(mini.loc["Ada":"Chen"])       # label slice: the end label IS included
print(mini.iloc[0:2])               # position slice: the end position is NOT included
```

**Rule of thumb:** `loc` = **l**abels, `iloc` = **i**nteger positions.

### Saving data

```python
df1.to_csv("student.csv")                              # default separator is ','
df1.to_excel("student.xlsx", index_label="index")      # needs: pip install openpyxl
```

---

## 7. Data analysis in action

The steps of a real analysis:

1. Never trust a summary blindly: *look* at the data
2. Check the quality of the data
3. Understand each variable on its own
4. Compare the groups (Pass vs Fail)
5. Find relationships between variables
6. Turn it into a decision

### 7.1 Why we must *look* at data: Anscombe's quartet

```python
x123 = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
x4   = [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]
anscombe = {
    "I":   (x123, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II":  (x123, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": (x123, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV":  (x4,   [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}

stats = pd.DataFrame({
    name: {"mean x": np.mean(x), "mean y": np.mean(y),
           "variance y": np.var(y, ddof=1), "correlation": np.corrcoef(x, y)[0, 1]}
    for name, (x, y) in anscombe.items()
}).T.round(2)
stats
```

The numbers are practically identical. Now plot them:

```python
fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
for ax, (name, (x, y)) in zip(axes.ravel(), anscombe.items()):
    ax.scatter(x, y, color="tab:blue")
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.array([3, 20])
    ax.plot(xs, slope * xs + intercept, color="tab:red")
    ax.set_title(f"Dataset {name}")
fig.suptitle("Same statistics, completely different stories", fontsize=14)
plt.tight_layout()
plt.show()
```

![Anscombe's quartet](images/02_anscombe.png)

> Same mean, same variance, same correlation, same trend line, four totally different realities. **Always plot your data.**

### 7.2 Check the data quality first

```python
print("Rows, columns:", df1.shape)
print("Missing values per column:")
print(df1.isna().sum())
print("Duplicate rows:", df1.duplicated().sum())
print("Attendance between 0 and 100 for everyone?", df1["Attendance_Percent"].between(0, 100).all())
print("Any negative study hours?", (df1["Study_Hours_Per_Day"] < 0).any())
```

### 7.3 One variable at a time

**How many students passed?**

```python
counts = df1["Result"].value_counts().reindex(["Pass", "Fail"])
percent = (df1["Result"].value_counts(normalize=True) * 100).round(1)
print(counts)
print(percent)

ax = counts.plot(kind="bar", color=["tab:green", "tab:red"], figsize=(5, 3.5), rot=0)
for i, value in enumerate(counts):
    ax.text(i, value + 1, str(value), ha="center", fontweight="bold")
ax.set_title("How many students passed?")
ax.set_ylabel("students")
plt.show()
```

![How many students passed?](images/03_pass_count.png)

**What does each variable look like?** A histogram shows the *shape* of the data. The dashed line is the mean.

```python
features = ["Study_Hours_Per_Day", "Attendance_Percent", "Assignment_Score", "Previous_Exam_Score"]

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.ravel(), features):
    ax.hist(df1[col], bins=15, color="steelblue", edgecolor="white")
    ax.axvline(df1[col].mean(), color="red", linestyle="--", label="mean")
    ax.set_title(col)
    ax.legend()
fig.suptitle("Distribution of each feature", fontsize=14)
plt.tight_layout()
plt.show()
```

![Distribution of each feature](images/04_histograms.png)

### 7.4 Compare the groups: Pass vs Fail

`groupby` is the **split → calculate → combine** pattern.

```python
summary = df1.groupby("Result")[features].mean().round(1)
summary
```

Averages hide the spread. A **box plot** shows the median, the middle 50% of the values and the outliers.

```python
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, col in zip(axes, features):
    groups = [df1.loc[df1["Result"] == r, col] for r in ["Pass", "Fail"]]
    ax.boxplot(groups)
    ax.set_xticklabels(["Pass", "Fail"])
    ax.set_title(col, fontsize=10)
fig.suptitle("Pass vs Fail: the spread of each feature", fontsize=14)
plt.tight_layout()
plt.show()
```

![Pass vs Fail box plots](images/05_boxplots.png)

### 7.5 Relationships between variables

A **scatter plot** puts every student on a map. Do the greens and the reds separate?

```python
plt.figure(figsize=(7, 5))
for result, color in [("Pass", "tab:green"), ("Fail", "tab:red")]:
    subset = df1[df1["Result"] == result]
    plt.scatter(subset["Study_Hours_Per_Day"], subset["Previous_Exam_Score"],
                c=color, label=result, alpha=0.75, edgecolors="white", s=60)
plt.xlabel("Study hours per day")
plt.ylabel("Previous exam score")
plt.title("Every dot is a student")
plt.legend()
plt.show()
```

![Scatter plot of study hours vs previous exam score](images/06_scatter.png)

The **correlation matrix** shows all relationships at once. Values near **+1** mean "move together", near **-1** "move in opposite directions", near **0** "no linear relationship".

```python
eda = df1.copy()                                      # work on a copy: df1 stays untouched
eda["Passed"] = (eda["Result"] == "Pass").astype(int)

corr = eda[features + ["Passed"]].corr()

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)))
ax.set_yticklabels(corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
fig.colorbar(im)
ax.set_title("Correlation matrix")
plt.tight_layout()
plt.show()
```

![Correlation matrix](images/07_correlation.png)

```python
# Which feature is most strongly linked to passing?
corr["Passed"].drop("Passed").sort_values(ascending=False)
```

### 7.6 From numbers to a decision

Turn a continuous column into **groups** with `pd.cut`, then ask: *what percentage of each group passes?*

```python
eda["Study_Group"] = pd.cut(eda["Study_Hours_Per_Day"],
                            bins=[0, 2, 4, 6, 8, 10],
                            labels=["0-2 h", "2-4 h", "4-6 h", "6-8 h", "8-10 h"])

pass_rate = eda.groupby("Study_Group", observed=True)["Passed"].mean() * 100

ax = pass_rate.plot(kind="bar", color="tab:blue", figsize=(7, 4), rot=0)
for i, value in enumerate(pass_rate):
    ax.text(i, value + 1, f"{value:.0f}%", ha="center", fontweight="bold")
ax.set_ylim(0, 110)
ax.set_ylabel("% of students who passed")
ax.set_xlabel("Study hours per day")
ax.set_title("Pass rate by daily study time")
plt.show()
```

![Pass rate by daily study time](images/08_pass_rate_by_study.png)

> **Two honest warnings**
> - **Correlation is not causation.** Students who study more pass more, but the data alone does not prove that studying *causes* passing.
> - This dataset is **synthetic**. Real data is messier, so real analysis needs even more care.

### 7.7 Your turn

> **Question:** Do students with attendance of 90% or more pass more often?

```python
# TODO: fill in the blanks (___)
high_attendance = eda["Attendance_Percent"] >= ___

eda.groupby(high_attendance)["Passed"].___() * 100
```

<details>
<summary>One possible solution</summary>

```python
high_attendance = eda["Attendance_Percent"] >= 90

(eda.groupby(high_attendance)["Passed"].mean() * 100).round(1)
```

</details>

---

## 8. Recap and cheat-sheet

- **Why:** data analysis turns data into decisions, and it is the foundation of every machine learning project
- **Python:** it reads like pseudo-code. Indentation is the syntax, the typing is strong, and the libraries do the heavy lifting
- **NumPy:** fast arrays, with no loops needed (vectorization)
- **pandas:** `DataFrame` and `Series` on top of NumPy: load, inspect, select, group
- **Visualization:** never trust numbers you have not plotted

### pandas cheat-sheet

| I want to... | Code |
|---|---|
| load a CSV | `pd.read_csv("file.csv")` |
| peek at the data | `df.head()`, `df.info()`, `df.describe()` |
| see the size | `df.shape` |
| select columns | `df["col"]`, `df[["a", "b"]]` |
| select rows | `df.loc[label]`, `df.iloc[position]`, `df[df["col"] > 5]` |
| remove a column | `df.drop("col", axis=1)` |
| count categories | `df["col"].value_counts()` |
| compare groups | `df.groupby("col")["other"].mean()` |
| check quality | `df.isna().sum()`, `df.duplicated().sum()` |
| correlations | `df.corr(numeric_only=True)` |
| draw a chart | `df["col"].plot(kind="hist")` or `plt.scatter(...)` |
| save the result | `df.to_csv("out.csv")` |

### Back to the beginning

Which feature did you guess matters most? Did the data agree with you?

> **You cannot improve what you cannot see.** Next time: we teach a computer to learn the rules from this very table, which is **machine learning**.

### P.S. About that name...

The name "pandas" has nothing to do with the animal. It comes from the term **panel data**, an econometrics term for multidimensional structured data sets.
