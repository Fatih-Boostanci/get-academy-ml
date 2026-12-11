# Python, VS Code & Jupyter Notebook Setup Guide

## Get Academy – Python and Machine Learning Course

Welcome to the Get Academy Python and Machine Learning course!

This guide explains how to prepare a Windows computer for the lessons.

We will use:

- **Visual Studio Code (VS Code)** for the Data Analysis with Python exercises.
- **Anaconda Navigator and Jupyter Notebook** for the Decision Tree exercises.
- **One Conda environment** for both tools, so that they use the same Python installation and packages.

> **Important:** You do not need to install Python separately. Anaconda Distribution includes Python and Conda. Using one Conda environment helps avoid conflicts between different Python installations.



This guide will help you prepare your computer for both parts of the course.

Follow the steps in order and copy the commands exactly as shown.

---

# PART 1 – Download the Course Materials

Before installing the development environment, download the course materials from GitHub.


## Step 1. Open the GitHub repository

Your instructor will share a GitHub link with you.
(https://github.com/Fatih-Boostanci/get-academy-ml)

1. Open the link in your web browser.
2. Find the green **Code** button.
3. Click **Code**.
4. Select **Download ZIP**.
5. Wait for the download to finish.

## Step 2. Extract the ZIP file

1. Open your Downloads folder.
2. Find the downloaded ZIP file.
3. Right-click it.
4. Select **Extract All**.
5. Extract the files.

Rename the extracted project folder to:

`get-academy-ml`

Move this folder directly to your C: drive.

Your final folder location should be:

`C:\get-academy-ml`

**Important:** Make sure that the `SETUP.md` and `environment.yml` files are directly inside `C:\get-academy-ml`, not inside another nested `get-academy-ml` folder.

## Step 3. Check the folder structure

Your course folder should look similar to this:

```text
get-academy-data-analysis-and-machine-learning/
│
├── README.md
├── SETUP.md
├── environment.yml
├── .gitignore
│
├── data/
│   └── student_pass_fail.csv
│   └── clean_titanic.csv
│
├── lesson/
│   ├── 01_Data_Analysis_with_Python.md
│   ├── 02_ML_Decision_Trees.md
│   └── 03_exercises.md 
│
└── notebooks/
    └── Data_Analysis_with_Python.ipynb
    └── ML_Decision_Trees.ipynb

```

The actual folders and files may change as the course develops.

Keep all course materials inside this main folder.

---

# PART 2 – Install Miniconda

Miniconda is a lightweight tool that helps us install Python and manage the libraries required for this course.

## Step 1. Download Miniconda

Visit the official download page:

[https://www.anaconda.com/docs/getting-started/miniconda/install](https://www.anaconda.com/docs/getting-started/miniconda/install)

Download:

- Operating System: Windows
- Architecture: 64-bit
- Installer: Windows 64-bit Graphical Installer

## Step 2. Install Miniconda

Run the downloaded installer.

Use the following settings:

1. Select **Just Me**.
2. Accept the default installation folder.
3. Leave **Add Miniconda3 to my PATH environment variable** unchecked.
4. Select **Register Miniconda3 as my default Python**.
5. Complete the installation.

**Important:** Do not add Miniconda to Windows PATH.

We will use Miniconda Prompt or Command Prompt to manage Python environments.

---

# PART 3 – Open Miniconda

After installation, we need to open a command window.

There are two ways to do this.

## Option A – Miniconda Prompt (Recommended)

1. Click the Windows Start button.
2. Search for `Miniconda Prompt`.
3. Open it.

You should see something similar to:

```text
(base) C:\Users\YourName>
```

The `(base)` text means Miniconda is active.

Continue to Part 4.


---

# PART 4 – Install Visual Studio Code

We will use VS Code during the first part of the course.

## Step 1. Download VS Code

Visit:

[https://code.visualstudio.com/](https://code.visualstudio.com/)

Download the Windows installer and complete the installation using the recommended settings.

## Step 2. Install the Python extension

1. Open VS Code.
2. Click the Extensions icon on the left side.
3. Search for `Python`.
4. Install **Python**, published by Microsoft.

## Step 3. Install the Jupyter extension

1. Open the Extensions panel again.
2. Search for `Jupyter`.
3. Install **Jupyter**, published by Microsoft.

We will use this extension during the second part of the course.

---

# PART 5 – Create the Course Environment

Now we will install Python and all the libraries required for the course.

We will use a configuration file named `environment.yml`.

This file ensures that everyone uses the same Python version and compatible libraries.

## Step 1. Open the course folder

Open Miniconda Prompt or Command Prompt.

Navigate to the course folder:

```cmd
cd C:\get-academy-ml
```

## Step 2. Check the environment.yml file

Make sure the file exists:

```text
C:\get-academy-ml\environment.yml
```

The file should contain:

```yaml
name: get-academy-ml

channels:
  - conda-forge

dependencies:
  - python=3.11
  - pip
  - ipykernel
  - numpy
  - pandas
  - matplotlib
  - seaborn
  - scikit-learn
  - pip:
      - notebook==6.5.7
```

You do not need to edit this file.

## Step 3. Create the environment

Enter:

```cmd
conda env create -f environment.yml
```

Press Enter.

Miniconda will automatically install:

- Python 3.11
- Jupyter Notebook 6.5.7
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- IPython Kernel

Wait until the installation is complete.

This may take several minutes.

## Step 4. Activate the environment

Enter:

```cmd
conda activate get-academy-ml
```

You should now see:

```text
(get-academy-ml) C:\get-academy-ml>
```

Your course environment is now active.

## Step 5. Check Python

Enter:

```cmd
python --version
```

Expected result:

```text
Python 3.11.x
```

Check Jupyter Notebook:

```cmd
jupyter notebook --version
```

Expected result:

```text
6.5.7
```

---

# PART 6 – Configure VS Code

We are now ready to use Python in VS Code.

## Step 1. Open the course folder

1. Open VS Code.
2. Select **File → Open Folder**.
3. Navigate to `C:\get-academy-ml`.
4. Select the folder.
5. Click **Select Folder**.

You should see the course folders and files in the Explorer panel on the left.

## Step 2. Select the Python interpreter

VS Code needs to know which Python installation to use.

1. Press `Ctrl + Shift + P`.

2. Search for:

   `Python: Select Interpreter`

3. Select the interpreter associated with:

   `get-academy-ml`

It should point to an installation similar to:

```text
C:\Users\YourName\miniconda3\envs\get-academy-ml\python.exe
```

The exact location may be different on your computer.

**Important:** Do not select the `(base)` environment or another Python installation.

If the environment does not appear in the list, restart VS Code and try again. You can also use **Enter interpreter path** and select the `python.exe` file inside the `get-academy-ml` environment folder.


---

# PART 7 – Jupyter Notebook (Second Part of the Course)

During the second part of the course, we will work with Jupyter Notebook.

Jupyter Notebook allows us to write and execute Python code in separate cells.

It is particularly useful for data analysis, visualization, and machine learning.

We have already installed Jupyter Notebook in Part 5.

## Step 1. Open Miniconda Prompt

Open Miniconda Prompt.

If it is not available, use the Command Prompt alternative described in Part 3.

## Step 2. Activate the course environment

Enter:

```cmd
conda activate get-academy-ml
```

## Step 3. Navigate to the course folder

Enter:

```cmd
cd C:\get-academy-ml
```

## Step 4. Start Jupyter Notebook

Enter:

```cmd
jupyter notebook
```

Jupyter Notebook should open automatically in your web browser.

You will see the files and folders inside the course directory.

## Step 5. Open a course notebook

1. Open the `notebooks` folder.
2. Find the notebook provided for the lesson.
3. Click the `.ipynb` file.

The notebook will open.

If prompted to select a kernel, choose:

`Python 3 (ipykernel)` or `Python 3 (get-academy-ml)`.

You are now ready to work with Jupyter Notebook.

---

# Troubleshooting

## Problem 1: Miniconda Prompt does not appear

Use Windows Command Prompt and run:

```cmd
%USERPROFILE%\miniconda3\Scripts\activate.bat
```

## Problem 2: Conda is not recognized

Make sure you have activated Miniconda first.

If necessary, use the full activation path shown above.

## Problem 3: The environment already exists

If the environment has already been created, do not create it again.

Simply activate it:

```cmd
conda activate get-academy-ml
```

## Problem 4: VS Code cannot find the Python interpreter

1. Press `Ctrl + Shift + P`.
2. Select `Python: Select Interpreter`.
3. Choose the `get-academy-ml` interpreter.

If it is missing, restart VS Code and try again.

## Problem 5: Jupyter Notebook cannot find the Python kernel

Activate the environment:

```cmd
conda activate get-academy-ml
```

Then run:

```cmd
python -m ipykernel install --user --name get-academy-ml --display-name "Python 3 (get-academy-ml)"
```

Restart Jupyter Notebook.

## Problem 6: A dataset cannot be found

Check the following:

- Is the dataset inside the `datasets` folder?
- Is the notebook inside the expected folder?
- Is the relative file path correct?

Remember that file paths depend on the location of your notebook.

---

# Installation Checklist

Before starting the course, make sure you have completed the following:

- [ ] Downloaded the course materials from GitHub.
- [ ] Extracted the files into `C:\get-academy-ml`.
- [ ] Installed Miniconda.
- [ ] Opened Miniconda Prompt or Command Prompt.
- [ ] Installed Visual Studio Code.
- [ ] Installed the Python extension.
- [ ] Installed the Jupyter extension.
- [ ] Created the `get-academy-ml` environment.
- [ ] Verified Python 3.11.
- [ ] Verified Jupyter Notebook 6.5.7.
- [ ] Selected the correct Python interpreter in VS Code.
- [ ] Successfully opened Jupyter Notebook.

## Congratulations!

Your computer is now ready for the Get Academy Python and Machine Learning course.

We will start with Python programming in VS Code and continue with data analysis and machine learning using Jupyter Notebook.

**See you in class!**


