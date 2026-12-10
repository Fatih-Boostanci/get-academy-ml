# NumPy & Pandas Crash Course

This document introduces **NumPy** and **Pandas**. NumPy is the core numerical computing package in Python, and its core type is the `ndarray`. Pandas uses `DataFrame`s and `Series` (the columns of a DataFrame) and provides powerful SQL-like queries.

### Readings

- [Introduction to Numpy and Pandas](https://cloudxlab.com/blog/numpy-pandas-introduction/)

### Table of Contents

- [NumPy](#numpy)
  - [Creating NumPy arrays](#creating-numpy-arrays)
  - [Using array-generating functions](#using-array-generating-functions)
  - [Indexing](#indexing)
  - [Fancy indexing](#fancy-indexing)
  - [Data computations](#data-computations)
- [Pandas](#pandas)
  - [About the dataset](#about-the-dataset)
  - [Reading data from CSV](#reading-data-from-csv)
  - [Indexing with brackets, dot notation, `loc` and `iloc`](#indexing-with-bracketdot-notation-loc-iloc)
  - [`to_csv` and `to_excel`](#to_csv-to_excel)

---

<a id="numpy"></a>

# NumPy

NumPy stands for "Numerical Python" (or "Numeric Python"). It is an open-source Python module that provides fast mathematical computation on arrays and matrices. Since **arrays and matrices are an essential part of the Machine Learning ecosystem**, NumPy, along with machine learning modules such as Scikit-learn, Pandas, Matplotlib and TensorFlow, completes the Python machine learning ecosystem.

In this lesson we work with several new packages and the data types they provide: the NumPy `ndarray` and the Pandas `Series` and `DataFrame`. These data types share many properties with `list`, but they are much more powerful.

The `numpy` package (module) is used in almost all numerical computation in Python. It provides high-performance vector, matrix and higher-dimensional data structures. It is implemented in C and Fortran, so when calculations are *vectorized* (formulated with vectors and matrices), performance is very good.

To use `numpy`, you need to import the module:

```python
import numpy as np
```

## Creating NumPy arrays

There are a number of ways to initialize new NumPy arrays, for example:

- converting from Python lists or tuples
- using functions that are dedicated to generating NumPy arrays, such as `arange`, `linspace`, etc.
- reading data from files

### From lists

To create new vector and matrix arrays from Python lists, we can use the `numpy.array` function.

```python
# a vector: the argument to the array function is a Python list
v = np.array([1, 2, 3, 4])
v
```

```text
array([1, 2, 3, 4])
```

```python
# a matrix: the argument to the array function is a nested Python list
M = np.array([[1, 2], [3, 4]])
M
```

```text
array([[1, 2],
       [3, 4]])
```

The `v` and `M` objects are both of the type `ndarray` that the `numpy` module provides.

```python
type(v), type(M)
```

```text
(numpy.ndarray, numpy.ndarray)
```

The difference between the `v` and `M` arrays is only their shapes. We can get information about the shape of an array by using the `ndarray.shape` property.

```python
v.shape
```

```text
(4,)
```

```python
M.shape
```

```text
(2, 2)
```

The number of elements in the array is available through the `ndarray.size` property:

```python
M.size
```

```text
4
```

Using the `dtype` (data type) property of an `ndarray`, we can see what type the data of an array has:

```python
M.dtype
```

```text
dtype('int64')
```

Common types that can be used with `dtype` are: `int`, `float`, `complex`, `bool` and `object` (string).

We can also explicitly define the bit size of the data types, for example: `int64`, `int16`, `float128`, `complex128`.

## Using array-generating functions

For larger arrays it is impractical to initialize the data manually using explicit Python lists. Instead, we can use one of the many functions in `numpy` that generate arrays of different forms. Some of the more common ones are:

```python
# create a range (the end value is not included)
x = np.arange(-1, 1, 0.1)  # arguments: start, stop, step
x
```

```text
array([-1.00000000e+00, -9.00000000e-01, -8.00000000e-01, -7.00000000e-01,
       -6.00000000e-01, -5.00000000e-01, -4.00000000e-01, -3.00000000e-01,
       -2.00000000e-01, -1.00000000e-01, -2.22044605e-16,  1.00000000e-01,
        2.00000000e-01,  3.00000000e-01,  4.00000000e-01,  5.00000000e-01,
        6.00000000e-01,  7.00000000e-01,  8.00000000e-01,  9.00000000e-01])
```

```python
# dtype is determined automatically unless specified
x.dtype
```

```text
dtype('float64')
```

```python
# range of integers
y = np.arange(0, 10, 1)  # arguments: start, stop, step
y
```

```text
array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
```

```python
y.dtype
```

```text
dtype('int64')
```

```python
# specifying dtype as float
z = np.arange(0, 10, 1, dtype=float)  # arguments: start, stop, step
z
```

```text
array([0., 1., 2., 3., 4., 5., 6., 7., 8., 9.])
```

```python
z.dtype
```

```text
dtype('float64')
```

```python
# zeros
np.zeros((3, 3))
```

```text
array([[0., 0., 0.],
       [0., 0., 0.],
       [0., 0., 0.]])
```

```python
# ones
np.ones((3, 3))
```

```text
array([[1., 1., 1.],
       [1., 1., 1.],
       [1., 1., 1.]])
```

```python
# ones as int
np.ones((3, 3), dtype=int)
```

```text
array([[1, 1, 1],
       [1, 1, 1],
       [1, 1, 1]])
```

## Indexing

We can index elements in an array using square brackets and indices:

```python
# v is a vector, and has only one dimension, taking one index
v
```

```text
array([1, 2, 3, 4])
```

```python
v[0]
```

```text
np.int64(1)
```

```python
# M is a matrix, or a 2-dimensional array, taking two indices
M[1, 1]
```

```text
np.int64(4)
```

```python
# If we omit an index of a multidimensional array, it returns the whole row
# (or, in general, an N-1 dimensional array)
M[1]
```

```text
array([3, 4])
```

We can assign new values to elements in an array using indexing:

```python
M[0, 0] = -1
M
```

```text
array([[-1,  2],
       [ 3,  4]])
```

## Fancy indexing

Fancy indexing is the name for when an array or list is used in place of an index:

```python
A = np.array([1, -2, -3, 4, 5])
A
```

```text
array([ 1, -2, -3,  4,  5])
```

```python
row_indices = [1, 2, 3]
A[row_indices]
```

```text
array([-2, -3,  4])
```

We can also index with *masks*: if the index mask is a NumPy array with data type `bool`, then an element is selected (`True`) or not (`False`) depending on the value of the mask at the position of each element:

```python
B = np.array([n for n in range(5)])
B
```

```text
array([0, 1, 2, 3, 4])
```

```python
row_mask = np.array([True, False, True, False, False])
B[row_mask]
```

```text
array([0, 2])
```

```python
# same thing
row_mask = np.array([1, 0, 1, 0, 0], dtype=bool)
B[row_mask]
```

```text
array([0, 2])
```

This feature is very useful for conditionally selecting elements from an array, for example by using comparison operators:

```python
x = np.arange(0, 10, 0.5)
x
```

```text
array([0. , 0.5, 1. , 1.5, 2. , 2.5, 3. , 3.5, 4. , 4.5, 5. , 5.5, 6. ,
       6.5, 7. , 7.5, 8. , 8.5, 9. , 9.5])
```

```python
# we want values of x that are at least 5 and have no decimal component
mask = (x >= 5) & (x % 1 == 0)
mask
```

```text
array([False, False, False, False, False, False, False, False, False,
       False,  True, False,  True, False,  True, False,  True, False,
        True, False])
```

```python
x[mask]
```

```text
array([5., 6., 7., 8., 9.])
```

```python
x[x > 5]
```

```text
array([5.5, 6. , 6.5, 7. , 7.5, 8. , 8.5, 9. , 9.5])
```

## Data computations

```python
v1 = np.arange(5)  # array([0, 1, 2, 3, 4])

np.mean(v1)
```

```text
np.float64(2.0)
```

```python
np.std(v1), np.var(v1)
```

```text
(np.float64(1.4142135623730951), np.float64(2.0))
```

```python
v1.min()
```

```text
np.int64(0)
```

```python
v1.max()
```

```text
np.int64(4)
```

```python
sum(v1)
```

```text
np.int64(10)
```

---

<a id="pandas"></a>

# Pandas

In this lesson we cover some basic features of [Pandas](http://pandas.pydata.org).

### Readings

- McKinney: [Chapter 4. NumPy Basics: Arrays and Vectorized Computation](http://proquest.safaribooksonline.com/book/programming/python/9781491957653/numpy-basics-arrays-and-vectorized-computation/numpy_html)
- McKinney: [Chapter 5. Getting Started with Pandas](http://proquest.safaribooksonline.com/book/programming/python/9781491957653/getting-started-with-pandas/pandas_html)

## What is Pandas?

Pandas is a software library written for the Python programming language for data manipulation and analysis. In particular, it offers data structures and operations for manipulating numerical tables and time series.

### Library features

- `DataFrame` object for data manipulation with integrated indexing
- Tools for reading and writing data between in-memory data structures and different file formats
- Data alignment and integrated handling of missing data
- Reshaping and pivoting of data sets
- Label-based slicing, fancy indexing and subsetting of large data sets
- Data structure column insertion and deletion
- Group-by engine allowing split-apply-combine operations on data sets
- Data set merging and joining
- Hierarchical axis indexing to work with high-dimensional data in a lower-dimensional data structure
- Time series functionality: date range generation and frequency conversion, moving window statistics, moving window linear regressions, date shifting and lagging

The library is highly optimized for performance, with critical code paths written in Cython or C.

## About the dataset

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

## Import modules

```python
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
```

## Reading data from CSV

```python
df1 = pd.read_csv("student_pass_fail.csv", index_col=None, header=0)
```

Each row represents **one student** and each column represents **one attribute** of the student.

```python
df1.head()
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

Using `index_col=0` turns the first column into the DataFrame index:

```python
df2 = pd.read_csv("student_pass_fail.csv", index_col=0, header=0)
df2.head()
```

```text
                     Attendance_Percent  Assignment_Score  \
Study_Hours_Per_Day                                         
7.97                              59.85             94.56   
4.95                              96.22             66.26   
8.73                              65.36             56.34   
7.28                              56.68             69.80   
1.85                              79.97             90.16   

                     Previous_Exam_Score Result  
Study_Hours_Per_Day                              
7.97                               59.53   Pass  
4.95                               48.06   Pass  
8.73                               70.30   Pass  
7.28                               54.02   Pass  
1.85                               37.16   Fail  
```

### Basic statistics of DataFrames

```python
print(df1.describe())
print("-----------------------------------------------------------------------")
print(df2.describe())
```

```text
       Study_Hours_Per_Day  Attendance_Percent  Assignment_Score  \
count           160.000000          160.000000        160.000000   
mean              5.409937           76.603625         68.807938   
std               2.467781           13.456544         19.323940   
min               1.070000           55.630000         35.350000   
25%               3.397500           64.995000         50.615000   
50%               5.310000           75.630000         72.390000   
75%               7.457500           89.997500         85.547500   
max               9.780000           99.660000         99.940000   

       Previous_Exam_Score  
count           160.000000  
mean             66.145437  
std               17.155089  
min               35.440000  
25%               53.607500  
50%               66.365000  
75%               80.857500  
max               94.730000  
-----------------------------------------------------------------------
       Attendance_Percent  Assignment_Score  Previous_Exam_Score
count          160.000000        160.000000           160.000000
mean            76.603625         68.807938            66.145437
std              13.456544         19.323940            17.155089
min              55.630000         35.350000            35.440000
25%              64.995000         50.615000            53.607500
50%              75.630000         72.390000            66.365000
75%              89.997500         85.547500            80.857500
max              99.660000         99.940000            94.730000
```

### Information about the index and columns

```python
df1.info()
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

```python
df2.info()
```

```text
<class 'pandas.DataFrame'>
Index: 160 entries, 7.97 to 7.92
Data columns (total 4 columns):
 #   Column               Non-Null Count  Dtype  
---  ------               --------------  -----  
 0   Attendance_Percent   160 non-null    float64
 1   Assignment_Score     160 non-null    float64
 2   Previous_Exam_Score  160 non-null    float64
 3   Result               160 non-null    str    
dtypes: float64(3), str(1)
memory usage: 6.2 KB
```

### Data types, shape and class balance

```python
# gives the datatype of each column
df1.dtypes
```

```text
Study_Hours_Per_Day    float64
Attendance_Percent     float64
Assignment_Score       float64
Previous_Exam_Score    float64
Result                     str
dtype: object
```

```python
# shape (dimensions) of the DataFrame
df1.shape
```

```text
(160, 5)
```

```python
df1.Result.value_counts()
```

```text
Result
Pass    96
Fail    64
Name: count, dtype: int64
```

### Dropping a column

```python
df2.drop("Assignment_Score", axis=1)
```

```text
                     Attendance_Percent  Previous_Exam_Score Result
Study_Hours_Per_Day                                                
7.97                              59.85                59.53   Pass
4.95                              96.22                48.06   Pass
8.73                              65.36                70.30   Pass
7.28                              56.68                54.02   Pass
1.85                              79.97                37.16   Fail
...                                 ...                  ...    ...
7.05                              69.74                41.56   Pass
3.53                              72.08                75.52   Pass
6.93                              85.86                77.80   Pass
7.54                              68.36                81.42   Pass
7.92                              97.70                86.93   Pass

[160 rows x 3 columns]
```

> **Note:** `drop` returns a new DataFrame by default; `df2` itself is not modified.

<a id="indexing2"></a>

## Indexing with bracket/dot notation, `loc`, `iloc`

Pandas has three indexing methods:

- `[ ]` and `.` work on **labels of columns**
- `.loc` works on **labels of indexes and columns**
- `.iloc` works on the **positions** of indexes and columns (so it only takes integers)

### Brackets only: column by header

```python
# to get a column (Series), use the column header
# (no need for .loc or .iloc)
df1["Result"]
```

```text
0      Pass
1      Pass
2      Pass
3      Pass
4      Fail
       ... 
155    Pass
156    Pass
157    Pass
158    Pass
159    Pass
Name: Result, Length: 160, dtype: str
```

```python
# for multiple columns, put a list inside the brackets (so two sets of brackets)
df1[["Previous_Exam_Score", "Result"]]
```

```text
     Previous_Exam_Score Result
0                  59.53   Pass
1                  48.06   Pass
2                  70.30   Pass
3                  54.02   Pass
4                  37.16   Fail
..                   ...    ...
155                41.56   Pass
156                75.52   Pass
157                77.80   Pass
158                81.42   Pass
159                86.93   Pass

[160 rows x 2 columns]
```

### Dot notation

```python
# if the column name has only alphanumerics (including underscores),
# we can use a dot instead of brackets and quotes
df1.Result
```

```text
0      Pass
1      Pass
2      Pass
3      Pass
4      Fail
       ... 
155    Pass
156    Pass
157    Pass
158    Pass
159    Pass
Name: Result, Length: 160, dtype: str
```

### `loc`: rows by index label

```python
# to get a row by label, use .loc with the row index
df2.loc[7.97]
```

```text
Attendance_Percent     59.85
Assignment_Score       94.56
Previous_Exam_Score    59.53
Result                  Pass
Name: 7.97, dtype: object
```

```python
# for multiple rows, put a list inside the brackets (so two sets of brackets)
df2.loc[[7.97, 1.85]]
```

```text
                     Attendance_Percent  Assignment_Score  \
Study_Hours_Per_Day                                         
7.97                              59.85             94.56   
1.85                              79.97             90.16   

                     Previous_Exam_Score Result  
Study_Hours_Per_Day                              
7.97                               59.53   Pass  
1.85                               37.16   Fail  
```

`.loc` also accepts a boolean condition, e.g. all students with an attendance of at least 97%:

```python
df2.loc[df2["Attendance_Percent"] >= 97]
```

```text
                     Attendance_Percent  Assignment_Score  \
Study_Hours_Per_Day                                         
5.05                              97.88             53.73   
8.40                              97.12             90.95   
1.57                              99.66             82.17   
7.70                              97.16             75.05   
8.49                              98.73             42.78   
7.88                              98.00             66.16   
8.68                              98.48             73.24   
9.63                              99.08             98.70   
7.92                              97.70             61.77   

                     Previous_Exam_Score Result  
Study_Hours_Per_Day                              
5.05                               68.95   Pass  
8.40                               53.97   Pass  
1.57                               72.56   Fail  
7.70                               39.32   Pass  
8.49                               57.34   Pass  
7.88                               94.42   Pass  
8.68                               45.86   Pass  
9.63                               80.00   Pass  
7.92                               86.93   Pass  
```

### `iloc`: rows (or columns) by position

```python
# to get a row by position, use .iloc with the row number
df1.iloc[0]
```

```text
Study_Hours_Per_Day     7.97
Attendance_Percent     59.85
Assignment_Score       94.56
Previous_Exam_Score    59.53
Result                  Pass
Name: 0, dtype: object
```

```python
# for multiple rows, put a list inside the brackets (so two sets of brackets)
df1.iloc[[0, 3]]
```

```text
   Study_Hours_Per_Day  Attendance_Percent  Assignment_Score  \
0                 7.97               59.85             94.56   
3                 7.28               56.68             69.80   

   Previous_Exam_Score Result  
0                59.53   Pass  
3                54.02   Pass  
```

```python
# or pass a slice
df1.iloc[2:10]
```

```text
   Study_Hours_Per_Day  Attendance_Percent  Assignment_Score  \
2                 8.73               65.36             56.34   
3                 7.28               56.68             69.80   
4                 1.85               79.97             90.16   
5                 9.78               71.69             77.42   
6                 7.85               92.34             87.29   
7                 8.07               91.37             69.63   
8                 2.15               69.27             76.14   
9                 5.05               97.88             53.73   

   Previous_Exam_Score Result  
2                70.30   Pass  
3                54.02   Pass  
4                37.16   Fail  
5                60.10   Pass  
6                63.45   Pass  
7                48.54   Pass  
8                69.35   Fail  
9                68.95   Pass  
```

```python
# iloc also works with columns
df1.iloc[:, [0, 2]]
```

```text
     Study_Hours_Per_Day  Assignment_Score
0                   7.97             94.56
1                   4.95             66.26
2                   8.73             56.34
3                   7.28             69.80
4                   1.85             90.16
..                   ...               ...
155                 7.05             54.81
156                 3.53             62.81
157                 6.93             74.71
158                 7.54             76.25
159                 7.92             61.77

[160 rows x 2 columns]
```

<a id="toread"></a>

## `to_csv`, `to_excel`

```python
# to_csv with defaults (sep=',')
df1.to_csv("student.csv")
```

```python
# use the sep option if the separator is not a comma (e.g. a tab-separated file)
df1.to_csv("student.tsv", sep="\t")
```

```python
# to_excel requires the openpyxl package
df1.to_excel("student.xlsx", index_label="index")
```

---

## P.S. About that name...

The name "Pandas" actually has nothing to do with the animal. It is derived from the term **"panel data"**, an econometrics term for multidimensional structured data sets.

![Baby pandas](http://wdy.h-cdn.co/assets/16/05/980x490/landscape-1454612525-baby-pandas.jpg)
