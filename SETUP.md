# Python Environment Setup
## GET Academy: Data Analysis with Python and Decision Trees

This guide explains how to prepare a Windows computer for the lessons.

We will use:

- **Visual Studio Code (VS Code)** for the Data Analysis with Python exercises.
- **Anaconda Navigator and Jupyter Notebook** for the Decision Tree exercises.
- **One Conda environment** for both tools, so that they use the same Python installation and packages.

> **Important:** You do not need to install Python separately. Anaconda Distribution includes Python and Conda. Using one Conda environment helps avoid conflicts between different Python installations.

---

## 1. Software requirements

Install the following applications:

1. [Anaconda Distribution](https://www.anaconda.com/download)
2. [Visual Studio Code](https://code.visualstudio.com/)

During the VS Code setup, you can select the options to add VS Code to the PATH and to open files or folders with VS Code.

After installing VS Code, open the Extensions panel and install these extensions:

- **Python** by Microsoft
- **Jupyter** by Microsoft

Anaconda Navigator is included with Anaconda Distribution. It provides a graphical interface for launching tools such as Jupyter Notebook.

---

## 2. Create the project folder

Download or clone the course repository. Open the project folder in VS Code.

The project structure should look similar to this:

```text
get-academy-data-and-machine-learning/
├── README.md
├── SETUP.md
├── requirements.txt
├── data/
├── lesson/
└── notebooks/
```

Keep the dataset files in the `data/` folder and the Jupyter notebooks in the `notebooks/` folder.

---

## 3. Open Anaconda Prompt

On Windows:

1. Open the Start menu.
2. Search for **Anaconda Prompt**.
3. Open it.

We will use Anaconda Prompt to create and configure the course environment.

---

## 4. Create a dedicated Conda environment

A Conda environment is an isolated workspace containing a specific Python version and the packages required by a project.

In Anaconda Prompt, run:

```bash
conda create -n get-academy-ml python=3.12 -y
```

Activate the environment:

```bash
conda activate get-academy-ml
```

You should see `(get-academy-ml)` at the beginning of the command prompt.

> Whenever you work on this course project from Anaconda Prompt, activate this environment first.

---

## 5. Install the required packages

Make sure the `get-academy-ml` environment is active.

Navigate to the project folder. For example:

```bash
cd path\to\get-academy-data-and-machine-learning
```

Install the packages listed in `requirements.txt`:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The course uses these main packages:

- `numpy` – numerical operations
- `pandas` – working with tabular data
- `matplotlib` – data visualization
- `scikit-learn` – machine learning
- `notebook` and `ipykernel` – running Jupyter notebooks

If you need to create or update `requirements.txt`, include:

```text
numpy
pandas
matplotlib
scikit-learn
notebook
ipykernel
```

---

## 6. Register the environment as a Jupyter kernel

While the `get-academy-ml` environment is still active, run:

```bash
python -m ipykernel install --user --name get-academy-ml --display-name "Python (GET Academy ML)"
```

This makes the environment available as a kernel in Jupyter Notebook.

---

## 7. Use the environment in Visual Studio Code

1. Open the project folder in VS Code.
2. Open a Python file or a Jupyter notebook.
3. Open the Command Palette with `Ctrl + Shift + P`.
4. Search for **Python: Select Interpreter**.
5. Select the interpreter named `get-academy-ml`.

If you are opening a notebook in VS Code, use the kernel selector in the top-right corner and select **Python (GET Academy ML)**.

VS Code should now run Python using the same environment that you configured in Anaconda.

---

## 8. Launch Jupyter Notebook from Anaconda Navigator

1. Open **Anaconda Navigator** from the Windows Start menu.
2. Find the environment selector on the Navigator Home page.
3. Select the `get-academy-ml` environment.
4. Find **Jupyter Notebook** and click **Launch**.
5. In the browser window, navigate to the project folder and open the notebook in `notebooks/`.

If Jupyter Notebook is not shown for the selected environment, return to Anaconda Prompt, activate the environment, and run:

```bash
conda activate get-academy-ml
python -m pip install notebook
```

Then close and reopen Anaconda Navigator.

Inside Jupyter Notebook, select the kernel named **Python (GET Academy ML)** if you are asked to choose one.

---

## 9. Verify the installation

Run the following code in a Python file or notebook:

```python
import sys
import numpy as np
import pandas as pd
import matplotlib
import sklearn

print("Python executable:", sys.executable)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
```

The Python executable path should point to the `get-academy-ml` environment.

You can also test that the main packages work:

```python
values = np.array([10, 20, 30, 40, 50])

print("Average:", np.mean(values))
```

If the code runs without errors, the main environment is ready.

---

## 10. Common problems

### VS Code cannot find the environment

- Make sure Anaconda is installed.
- Open a new VS Code window after creating the environment.
- Run **Python: Select Interpreter** again.
- If necessary, restart VS Code.

### Jupyter does not show the expected kernel

Open Anaconda Prompt and run:

```bash
conda activate get-academy-ml
python -m ipykernel install --user --name get-academy-ml --display-name "Python (GET Academy ML)"
```

Restart Jupyter Notebook and select the **Python (GET Academy ML)** kernel.

### A package cannot be imported

First check that the correct environment is active:

```bash
conda activate get-academy-ml
```

Then install the project requirements again:

```bash
python -m pip install -r requirements.txt
```

### Anaconda Navigator does not open

Try opening **Anaconda Prompt** from the Start menu. If it opens, activate the course environment and test Jupyter directly:

```bash
conda activate get-academy-ml
jupyter notebook
```

If Anaconda Prompt also fails, the Anaconda installation may need repair or reinstalling.

---

# Instructor Notes: Preparing a Clean Computer

This section is for the instructor preparing their own computer. Students with no existing Python installation can start from Section 1.

## A. Before uninstalling anything

- Back up notebooks, scripts, datasets, and other files you want to keep.
- Make a note of any existing Conda environments that contain work you need.
- Check whether another application depends on your current Python installation.
- Do not delete project folders or personal files when uninstalling software.

## B. Remove old installations (Windows)

If you want to start with a clean setup:

1. Open **Settings → Apps → Installed apps**.
2. Uninstall the existing **Anaconda Distribution**.
3. Uninstall standalone Python installations only if you are sure that no other application or project depends on them.
4. Restart Windows.

Do not manually delete folders until you have checked that they contain only the old installation and no personal work.

If you remove leftover Anaconda or Python folders, check the relevant installation directories and user-level folders carefully. Also review old Anaconda/Python entries in the Windows PATH environment variable and remove only entries that point to installations you have uninstalled.

You can check the PATH entries by searching Windows for **Edit the system environment variables**, opening **Environment Variables**, and reviewing the user and system `Path` values.

## C. Install Anaconda and configure the course environment

1. Install Anaconda Distribution from the official website.
2. Install VS Code and its Python and Jupyter extensions.
3. Follow Sections 3–6 to create the `get-academy-ml` environment and install the packages.
4. Follow Sections 7–8 to connect VS Code and Anaconda Navigator to that environment.
5. Complete the verification in Section 9.

## D. Test both teaching workflows

Before the lesson, test the two workflows separately:

**Part 1 – Data Analysis with Python**
- Open the project in VS Code.
- Select the `get-academy-ml` interpreter.
- Run the data analysis examples.
- Confirm that NumPy, Pandas, and Matplotlib work.

**Part 2 – Decision Trees**
- Open Anaconda Navigator.
- Select the `get-academy-ml` environment.
- Launch Jupyter Notebook.
- Open the Decision Tree notebook.
- Select the `Python (GET Academy ML)` kernel.
- Run the notebook from the first cell to the last cell.

Also check that the CSV file paths in the notebooks work from the repository's folder structure.

---

## Final checklist

- [ ] Anaconda Distribution is installed.
- [ ] VS Code is installed.
- [ ] Python and Jupyter extensions are installed in VS Code.
- [ ] The `get-academy-ml` Conda environment has been created.
- [ ] All required packages have been installed.
- [ ] The Jupyter kernel has been registered.
- [ ] VS Code uses the `get-academy-ml` environment.
- [ ] Anaconda Navigator launches Jupyter Notebook.
- [ ] Both lesson notebooks run without errors.




# Python, VS Code & Jupyter Notebook Setup Guide

## Get Academy – Python and Machine Learning Course

Welcome to the Get Academy Python and Machine Learning course!

In this course, we will use two main development tools:

1. **Visual Studio Code (VS Code):** For the first part of the course, we will write and run Python programs using `.py` files.
2. **Jupyter Notebook:** For the second part, we will use interactive notebooks (`.ipynb`) for data analysis and machine learning exercises.

This guide will help you prepare your computer for both parts of the course.

**No previous Python or programming experience is required.**

Follow the steps in order and copy the commands exactly as shown.

---

# PART 1 – Download the Course Materials

Before installing the development environment, download the course materials from GitHub.

## Step 1. Open the GitHub repository

Your instructor will share a GitHub link with you.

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

**Important:** Make sure that the `setup.md` and `environment.yml` files are directly inside `C:\get-academy-ml`, not inside another nested `get-academy-ml` folder.

## Step 3. Check the folder structure

Your course folder should look similar to this:

```text
C:\get-academy-ml
│
├── setup.md
├── environment.yml
│
├── python-basics
│   ├── 01_variables.py
│   ├── 02_data_types.py
│   └── 03_loops.py
│
├── data-analysis
│
├── notebooks
│   ├── 01_numpy.ipynb
│   ├── 02_pandas.ipynb
│   └── 03_visualization.ipynb
│
└── datasets
    ├── sample_data.csv
    └── ...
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

## Option B – Command Prompt (Alternative)

Sometimes Miniconda Prompt does not appear in the Windows Start Menu.

This does not mean the installation failed.

**Step 1.** Press `Windows + R`.

**Step 2.** Type:

```text
cmd
```

**Step 3.** Press Enter.

**Step 4.** Copy and paste:

```cmd
%USERPROFILE%\miniconda3\Scripts\activate.bat
```

Press Enter.

You should now see:

```text
(base) C:\Users\YourName>
```

Miniconda is now active.

**Note:** This command assumes Miniconda was installed in its default location. If you selected another location, use that installation folder's `Scripts\activate.bat` file.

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

# PART 7 – First Python Exercise in VS Code

During the first part of the course, we will use ordinary Python files with the `.py` extension.

## Step 1. Open the python-basics folder

In VS Code, find the `python-basics` folder.

If it does not exist yet, create it inside the main course folder.

## Step 2. Create your first Python file

1. Right-click the `python-basics` folder.
2. Select **New File**.
3. Name the file:

   `hello.py`

## Step 3. Write your first Python program

Copy the following code into the file:

```python
print("Hello, Get Academy!")

name = "Student"

print("Welcome to the Python course,", name)
```

Save the file using `Ctrl + S`.

## Step 4. Run your Python program

1. Make sure `hello.py` is open.
2. Click the **Run Python File** button (the play icon) in the upper-right corner of VS Code.

You should see the following output in the Terminal:

```text
Hello, Get Academy!
Welcome to the Python course, Student
```

Congratulations! You have successfully run your first Python program.

## Step 5. Test the installed libraries

Create another file named:

`test_libraries.py`

Copy this code:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)

print("All libraries imported successfully!")
```

Run the file using the Run Python File button.

If you see the success message without errors, your Python environment is working correctly.

---

# PART 8 – Jupyter Notebook (Second Part of the Course)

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

# PART 9 – Working with Course Datasets

During the course, we will use different datasets for our exercises.

All datasets will be stored in the `datasets` folder.

For example:

```text
C:\get-academy-ml
│
├── notebooks
│   └── 01_pandas.ipynb
│
└── datasets
    └── sample_data.csv
```

When reading a dataset from a notebook, use a relative file path:

```python
import pandas as pd

df = pd.read_csv("../datasets/sample_data.csv")

df.head()
```

This example assumes that the notebook is inside the `notebooks` folder.

Relative file paths make it easier for everyone to work with the same course materials without changing their personal computer settings.

---

# PART 10 – How to Start Working Next Time

You do not need to reinstall anything when you restart your computer.

## For VS Code exercises

1. Open VS Code.
2. Open `C:\get-academy-ml`.
3. Make sure the `get-academy-ml` Python interpreter is selected.
4. Open the required `.py` file.
5. Click **Run Python File**.

## For Jupyter Notebook exercises

1. Open Miniconda Prompt.
2. Activate the environment:

```cmd
conda activate get-academy-ml
```

3. Navigate to the course folder:

```cmd
cd C:\get-academy-ml
```

4. Start Jupyter Notebook:

```cmd
jupyter notebook
```

That's it!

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
- [ ] Successfully executed the first Python program.
- [ ] Successfully opened Jupyter Notebook.

## Congratulations!

Your computer is now ready for the Get Academy Python and Machine Learning course.

We will start with Python programming in VS Code and continue with data analysis and machine learning using Jupyter Notebook.

**See you in class!**


*******************************************************

@echo off

call "%USERPROFILE%\miniconda3\Scripts\activate.bat" get-academy-ml

cd /d C:\get-academy-ml

jupyter notebook

pause

********************************************************
@echo off

call "%USERPROFILE%\miniconda3\Scripts\activate.bat" get-academy-ml

cd /d C:\get-academy-ml

code .



