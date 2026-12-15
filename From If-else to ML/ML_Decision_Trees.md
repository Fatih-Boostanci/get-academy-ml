# From If/Else to Machine Learning

## The day the computer writes the `if`

> You have written thousands of `if` statements.
> **Today, the computer writes one for you.**

### By the end of this lesson you will be able to

1. **Explain** what "training a model" means, and how it differs from writing the rules yourself
2. **Place** ChatGPT and Claude on the AI map, next to the model we build today
3. **Read** a decision tree as the `if/else` code you already know
4. **Judge** whether a model deserves your trust
5. **See** how a trained model ends up inside an ordinary web app

You do **not** need to memorise any function names. The ideas are what matter.

### Table of Contents

1. [You are the model](#1-you-are-the-model)
2. [The map: where are we going?](#2-the-map-where-are-we-going)
3. [The whole journey, from a question to an app](#3-the-whole-journey-from-a-question-to-an-app)
4. [Opening the box: why did that work?](#4-opening-the-box-why-did-that-work)
5. [Recap: the five most important things](#5-recap-the-five-most-important-things)
6. [Appendix A: The whole lesson in eight lines](#appendix-a-the-whole-lesson-in-eight-lines)
7. [Appendix B: Types of machine learning](#appendix-b-types-of-machine-learning)
8. [Appendix C: More ways to measure a model](#appendix-c-more-ways-to-measure-a-model)
9. [Appendix D: Your turn: experiment](#appendix-d-your-turn-experiment)
10. [Glossary](#glossary)

---

## 1. You are the model

Last time we analysed a table of students. Today we have **the same four columns, but 2,000 students**.

Here are three of them. The exam is next week.

| Student | Study hours per day | Attendance % | Assignment score | Previous exam score |
|---|---|---|---|---|
| 6 | 8.97 | 74.06 | 65.12 | 64.47 |
| 101 | 2.19 | 79.59 | 70.93 | 64.07 |
| 94 | 6.62 | 59.93 | 44.06 | 79.16 |

> 💬 **Ask the room:** Who passes? Who fails? **Write your three answers down**, we will check them at the end.

Notice what you just did. Nobody gave you a rule. You looked at some numbers, used your **experience**, and made a **prediction**.

**That is exactly what a machine learning model does.** The only question is where its experience comes from.

---

## 2. The map: where are we going?

![The journey](images/journey.png)

* **Last lesson, we found the pattern** by looking at charts: students who pass study more hours.
* **Today, the computer finds the pattern.** Then it uses it on students it has never met.

### "AI? You mean ChatGPT?"

![The AI map](images/ai_map.png)

Follow the boxes from the outside in:

* **AI** is the big umbrella. It even includes programs where humans wrote every rule.
* **Machine learning** is the part that **learns from examples**. This is where we are today.
* **ChatGPT and Claude** live in the innermost box. They are machine learning too, at an enormous scale.

> 💬 **Ask the room:** Where would you place the spam filter in your inbox? And face unlock on your phone?

### Why should a developer care?

Because **some rules are impossible to write by hand**. Try writing an `if` that recognises spam. Spammers change one word and your rule is dead.

You have probably met a few of these this week:

| Where | What goes in | What comes out |
|---|---|---|
| 📧 Your inbox | words, sender, links | spam or not? |
| 💳 Your bank | amount, place, time | fraud or not? |
| 🎬 Streaming | what you watched | what will you watch next? |
| 🛒 Web shop | visits, purchases | will this customer leave? |
| 🎫 Support desk | text of the ticket | which team should get it? |
| 🎓 **Today** | **four numbers about a student** | **pass or fail?** |

**Every row has the same shape: something goes in, a prediction comes out.** Learn one, and you understand the idea behind all of them.

---

## 3. The whole journey, from a question to an app

You will not understand every line, and that is fine. **Follow the story.** We open the box afterwards.

### Step 1: The problem

Imagine you build the backend of a school's learning platform. The teachers ask:

> **"Can the system warn us about students who are likely to fail, while there is still time to help them?"**

After the exam it is too late. If a school knew earlier, a teacher could offer help while it still matters.

That is a **prediction problem**. In ML language it is a **classification** problem, because the answer is a **category**: *Pass* or *Fail*.

What we want is a small machine like this:

![A model as a black box](images/black_box.png)

*A model is a box: values go in, a prediction comes out. (This one reads tweets. Ours will read four numbers about a student.)*

```
Study hours, attendance, assignment score, previous exam score   →   [ MODEL ]   →   Pass or Fail
```

> 🔮 **Predict:** In the last lesson you guessed which of the four numbers matters most, and you checked it with a chart. **Keep that guess in mind.** At the end of today, the *model* will give its own answer. Will it agree?

### Step 2: The data

Each row of the table is one student. This time it also has the answer column, `Result`.

Now meet two words that are at the heart of machine learning:

| Column | Its role | In plain words |
|---|---|---|
| `Study_Hours_Per_Day`, `Attendance_Percent`, `Assignment_Score`, `Previous_Exam_Score` | **Features** | the **inputs**: what we **know** about a student *before* the exam |
| `Result` | **Target** | the **answer**: what we **want to predict** |

* 📌 **Features = what we know before the exam: the four number columns.** They go **in**.
* 📌 **Target = what we want to know (predict).** `Result`. It comes **out**.

> The idea of ML: learn from rows where we **know** the target, then predict for new students where we **do not**.

> ⚠️ The data is **synthetic**: generated by a program for teaching. It shows how the method works. It proves nothing about real students.

Loading the table and separating features from target takes only a few lines:

```python
import pandas as pd

students = pd.read_csv("student_results_2000.csv")   # one row = one student

X = students.drop(columns="Result")   # features (what goes in)
y = students["Result"]                # target (what should come out)
```

*(Capital `X` and small `y` are just a tradition.)*

#### The baseline: a model that has learned nothing

1,200 of the 2,000 students passed. If I **always** say "Pass" without looking at anything, how often am I right?

**60%.** Remember that number. **A model that scores 60% here has learned nothing.**

### Step 3: Hide some students (split the data into three parts)

Before training, we put some students **aside**, so that we can later check the model on people it has never seen. Think of an exam:

| Part | Share | Exam analogy | What we use it for |
|---|---|---|---|
| 📚 **Train** | 60% (1,200 students) | **practice exercises** | the model **learns** from these |
| 📝 **Validation** | 20% (400 students) | **mock exam** | check progress and **decide what to change** |
| 🔒 **Test** | 20% (400 students) | **the real exam, in a sealed envelope** | opened **once**, at the very end |

```python
from sklearn.model_selection import train_test_split

# First put 400 students in a "safe": the TEST set
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=400, random_state=42, stratify=y)

# From the rest, take 400 for VALIDATION. The remaining 1,200 are for TRAINING.
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=400, random_state=42, stratify=y_rest)
```

* `random_state=42`: the same random split every time, so we all get the same numbers.
* `stratify`: keeps 60% Pass / 40% Fail in every part.

### Step 4: First, you write the rule

No machine learning yet. Just you, an `if`, and what you learned last time: **study hours matter most**.

> 💬 **Ask the room:** Pass if a student studies at least ___ hours a day. Which number should we use?

```python
def our_rule(student):
    if student["Study_Hours_Per_Day"] >= 5:
        return "Pass"
    else:
        return "Fail"
```

On the validation set this rule is right for about **77%** of the students. That is clearly better than 60%. One `if` and a bit of knowledge already beat blind guessing.

### Step 5: Now the computer writes the rule

We give it 1,200 students **with** their results, and allow it **one single question**.

> 💬 **Ask the room:** Four columns, thousands of possible cut-offs. Which question will it choose?

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(max_depth=1, random_state=42)   # you may ask only ONE question
model.fit(X_train, y_train)                                    # fit() = LEARN
```

What did it learn? Printed as code:

```python
if Study_Hours_Per_Day <= 4.855:
    return "Fail"
else:
    return "Pass"
```

#### 🤯 Look at what just happened

**Nobody told the computer that study hours matter. Nobody told it "about 5".** It found both in the data.

Is it any good?

```python
from sklearn.metrics import accuracy_score

answers = model.predict(X_val)                    # predict() = ANSWER
print(accuracy_score(y_val, answers))             # share of correct answers (accuracy)
```

| Method | Validation accuracy |
|---|---|
| Always say "Pass" | 60.0% |
| Our own hand-written rule | 77.0% |
| First model (1 question) | 76.8% |

**Human and machine are practically tied.** The computer learned our rule, but it is still wrong for almost **1 in 4** students. Not good enough.

### Step 6: Can we improve it?

> 💬 **Ask the room:** It may only ask **one** question per student. What would you change?

We can let the model ask more questions in a row. The setting is called `max_depth`:

```python
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
print(model.score(X_val, y_val))     # score() = accuracy
```

With 3 questions, validation accuracy rises to **81%**. More questions helped. So why not **twelve**?

> 💬 **Ask the room:** More questions, better model? Hands up if you think the line keeps going up.

Let us train twelve models, one for each depth, and measure two scores: on students the model **has seen** (train) and on students it has **not seen** (validation).

```python
for depth in range(1, 13):
    m = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
    print(depth, m.score(X_train, y_train), m.score(X_val, y_val))
```

![Overfitting curve](images/overfitting_curve.png)

Read the chart slowly:

* **Grey line:** with 12 questions the model is right about **every** student it learned from (100%). Perfect!
* **Orange line:** on **new** students it gets better until 4 questions (84.5%), then slightly **worse** (80.2% at 12 questions).

It stopped learning the pattern and started **memorising the students**. This is called **overfitting**.

| Depth | Train accuracy | Validation accuracy |
|---|---|---|
| 1 | 76.0% | 76.8% |
| 2 | 79.2% | 80.2% |
| 3 | 80.7% | 81.0% |
| **4** | **87.4%** | **84.5%** ← best |
| 6 | 93.2% | 82.3% |
| 8 | 97.1% | 81.2% |
| 12 | 100.0% | 80.2% |

The train score keeps climbing, but that is an illusion. **Only the score on new students counts.**

> 💬 **Ask the room:** Did you ever memorise old exam answers, and then get a new question? That is overfitting.

### Step 7: The final exam

We choose 4 questions. Now we open the safe: **400 students that nobody has touched**. We do this **once**.

```python
final_model = DecisionTreeClassifier(max_depth=4, random_state=42)
final_model.fit(X_train, y_train)

test_answers = final_model.predict(X_test)
print(accuracy_score(y_test, test_answers))     # the final exam
```

Result: **81.75% correct**, about 8 out of 10 on students it has never seen. A little lower than in Step 6, and that is normal: we *picked* the winner on the validation students, so that score was slightly flattering.

Now look at the two kinds of mistakes (the *confusion matrix*):

![Confusion matrix](images/confusion_matrix.png)

Rows are what really happened, columns are what the model said.

| | Model: Fail | Model: Pass |
|---|---|---|
| **Really failed** | 113 ✅ | **47** ❌ |
| **Really passed** | **26** ❌ | 214 ✅ |

* **Top right (47):** the model said "Pass", but the student **failed**. Nobody offered help.
* **Bottom left (26):** the model said "Fail", but the student **passed**. They got help they did not need.

> 💬 **Ask the room:** Which mistake is worse? Would your answer be the same for a spam filter?

**One number never tells the whole story. Always ask *which* mistakes a model makes.**

### Step 8: Use it

Training is finished. Now we need just one line to ask about one new student:

```python
new_student = pd.DataFrame([{
    "Study_Hours_Per_Day": 3.5,
    "Attendance_Percent": 80,
    "Assignment_Score": 70,
    "Previous_Exam_Score": 75,
}])

final_model.predict(new_student)[0]     # → "Pass"
```

There is no training here. The finished model simply answers.

And now something you know very well: **a web app**. The trained model is placed inside a small HTML page. Because a tree is already `if/else`, the app needs no Python: it walks through the same `if/else` in JavaScript. You move sliders, change the student's numbers, and see the model's decision immediately.

> 💬 **Ask the room:** Give me your own numbers! Then: what is the **smallest change** that turns a "Fail" into a "Pass"?

### What did we just do?

**A question → data → a first try → a check → a better try → a final exam → an app.**

That is the whole journey. You could build the app part today. **Now let us understand the part in the middle.**

The same journey, as the general machine learning workflow:

![Machine learning workflow](images/ml_workflow.png)

1. **Extract features:** turn raw data into numbers the model can read.
2. **Split the dataset:** train and test (we used three parts).
3. **Train the model:** `fit()`.
4. **Evaluate:** measure on data it has not seen. If you are not happy, go back to step 3.

---

## 4. Opening the box: why did that work?

### 4.1 What does "training" mean?

![Rules vs learning](images/rules_vs_learning.png)

* In **programming**, you write the rules. The computer gives the answers.
* In **machine learning**, you give the answers. The computer finds the rules.

**A trained model is a set of rules found in data.** In Step 4 *you* wrote the rule. In Step 5 the computer did.

### 4.2 You can already read this model

![A decision tree is nested if/else](images/tree_if_else.png)

The tree on the left and the code on the right are **the same thing**. One box in the tree is one `if`. You have always written the numbers yourself. Here **the computer chose the questions and the numbers (4.855 and 81.15).**

> 💬 **Ask the room:** A student studies 3 hours a day and has an assignment score of 90. Follow the arrows. Pass or fail?
>
> *(Answer: 3 ≤ 4.855 → yes. 90 ≤ 81.15 → no. Result: **Pass**.)*

The same trained 2-level tree, written as code:

```python
if Study_Hours_Per_Day <= 4.855:
    if Assignment_Score <= 81.15:
        return "Fail"
    else:
        return "Pass"
else:
    return "Pass"   # (this branch actually splits once more, but both leaves say "Pass")
```

The logic is identical in Python, JavaScript and C#. Only the syntax changes:

| | Python | JavaScript | C# |
|---|---|---|---|
| A block is marked by | `:` and **indentation** | `{ }` | `{ }` |
| Read a value | `student["Assignment_Score"]` | `student.assignmentScore` | `student.AssignmentScore` |

So what is new? **Not the `if`. The new thing is who chose the question and the number.**

> 📝 **Note:** In the real tree, the right branch has one more split on assignment score at 63.72, but both leaves say "Pass". The algorithm may make such a split because it makes the groups "purer", even when the prediction does not change.

#### Tree vocabulary

![Anatomy of a decision tree](images/tree_anatomy.jpg)

*(The numbers in this picture are examples to show the terms. They are not the output of our model.)*

| Term | Meaning |
|---|---|
| **Root** | the first question |
| **Branch** | the True / False path |
| **Internal node** | a question in the middle |
| **Leaf** | the final answer |
| **Max depth** | the number of questions in a row |

### 4.3 How does it find the best question?

No magic. **It tries them and keeps the best one.** We can do the same with a plain `for` loop: try every cut-off from 1.0 to 9.9 and measure the share of correct answers each time.

![Searching for the best cut-off](images/cutoff_search.png)

Our loop found **4.8**. The model found **4.855**. Almost the same.

**You just trained a model with a `for` loop.**

The real algorithm does this for **all four columns**, then repeats it inside each branch. It uses a slightly smarter score than "share of correct answers" (it is called **Gini**: it measures how mixed a group is, and the more a group is made of a single class, the "purer" it is and the better the score), but the idea is the same.

### 4.4 Why must we hide the answer?

Early on we removed `Result` from the features. What happens if we "forget"?

> 💬 **Ask the room:** What will the model learn if the answer is one of its inputs? How high will it score?

If we add the answer to the inputs by "mistake" and train a 1-question model:

* Validation score: **100%**
* The model uses only that column (importance 1.0). It ignores study hours and everything else.

**100%, and completely useless.** It just reads the answer. Next week, before the exam, that column is **empty**. The model would have nothing to say.

This mistake is called **data leakage**.

> **Test every feature with one question: will I know this value at the moment I need the prediction?**
>
> And if a result looks too good to be true, it usually is.

### 4.5 Why three groups of students?

![Three exams](images/three_exams.png)

> 💬 **Ask the room:** A friend says: "My model is 100% accurate!" What is your first question?

**"On which data?"** You now know why. In Step 6 our twelve-question model was also 100% accurate, on students it had already seen.

### 4.6 Training and using are two different things

| | **Training** `fit()` | **Using** `predict()` |
|---|---|---|
| What goes in | features **and answers** | only features |
| What comes out | a model | a prediction |
| How often | once in a while | every time someone presses the button |
| Does the model change? | **yes** | **no** |
| In our lesson | 1,200 students | you, moving the sliders |

**It is the same with ChatGPT and Claude:** training takes huge amounts of data and computing power. When you write a message, you are **using** a model that is already trained.

### 4.7 Who did what?

| Tool | Its job today |
|---|---|
| **Jupyter** | the place where we tried things step by step |
| **pandas** | held the table of students |
| **NumPy** | fast numbers: the cut-offs, and finding the best score |
| **scikit-learn** | learned the rules: `fit()`, then `predict()` |
| **JavaScript** | used the finished rules in the app |

---

## 5. Recap: the five most important things

### Back to the beginning: your three students

You wrote down three predictions. Here is what the model says, and what really happened:

| Student | Model says | Really happened |
|---|---|---|
| 6 | Pass | Pass ✅ |
| 101 | Fail | Fail ✅ |
| 94 | Pass | **Fail** ❌ |

None of the three was in the training data.

> 💬 **Ask the room:** Who got all three right? Did you and the model make the **same mistake**?

Student 94 studied more than average (6.62 hours) and still failed. But attendance was low (59.9%) and the assignment score was low too (44.1). Life contains things that are not in our four columns. **A model gives you a good guess, not the truth.**

### And which column mattered most?

Last lesson we asked the same question and answered it with a chart. Now we ask the model:

```python
importance = pd.Series(final_model.feature_importances_, index=X.columns)
```

![Feature importance](images/feature_importance.png)

| Column | Importance |
|---|---|
| Study_Hours_Per_Day | 54% |
| Assignment_Score | 26% |
| Previous_Exam_Score | 19% |
| Attendance_Percent | 1% |

**Study hours again.** Last time you saw it in the data. This time the computer found it on its own. (And it is still a pattern, not proof of a cause.)

### ⭐ The five most important things we learned today

**1. Machine learning finds the rules. You provide the examples.**
You used to write the `if`. Now you give data and answers, and the computer searches for the `if`.

**2. A decision tree is `if/else`, chosen by data.**
You can read it, question it and run it in Python, JavaScript or C#.

**3. Only the score on new data counts.**
100% on data the model has already seen means memory, not understanding.

**4. Features go in, the target comes out. Never mix them.**
Only use what you will really know at the moment of the prediction.

**5. Training happens once in a while. Using happens all the time.**
And a trained model is just another part of your app.

**ChatGPT and our little tree are relatives:** one is gigantic, one fits on a page, and both learned from examples.

### Before you go

> 💬 **Ask the room:**
> 1. Explain "training a model" to a colleague in **one sentence**.
> 2. Think of an app you have built. **What could it predict?** What would be the features, and what would be the target?

> **An hour ago, you were the only one who could write your `if` statements.**
> **Now you know how to teach a computer to write them.**

**Next time:** one tree makes mistakes. What happens if we ask **a hundred trees** and let them vote? 🌳🌳🌳

---

## Appendix A: The whole lesson in eight lines

```python
students = pd.read_csv("student_results_2000.csv")                         # 1. load the data
X, y = students.drop(columns="Result"), students["Result"]                 # 2. features and target
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=400, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=400, random_state=42, stratify=y_rest)
model = DecisionTreeClassifier(max_depth=4, random_state=42)               # 3. choose a model
model.fit(X_train, y_train)                                                # 4. learn
print(model.score(X_val, y_val))                                           # 5. check, then improve
print(model.score(X_test, y_test))                                         # 6. final exam, once
```

To keep a trained model for later: `joblib.dump(model, "model.joblib")`, and then `joblib.load("model.joblib")`.

---

## Appendix B: Types of machine learning

![Types of machine learning](images/types.png)

* **Supervised learning:** the examples come **with answers**. This is what we did today.
    * **Classification** predicts a **category** (pass or fail, spam or not).
    * **Regression** predicts a **number** (a price, a temperature).
* **Unsupervised learning:** the examples have **no answers**. The computer looks for groups or unusual cases by itself.
* **Reinforcement learning** (not in the picture): learning by trial, error and reward.

![Chess analogy](images/chess.jpg)

*Learning chess **with** a coach who tells you what is right, and **without** one.*

---

## Appendix C: More ways to measure a model

Accuracy is not the only measure. In our example, "positive" means that the model says **Pass**.

![Metrics](images/metrics.png)

* **TP:** said Pass, really passed. **TN:** said Fail, really failed.
* **FP:** said Pass, really failed. **FN:** said Fail, really passed.

From our final exam matrix (TP = 214, TN = 113, FP = 47, FN = 26):

| Metric | Calculation | Result | What it tells us |
|---|---|---|---|
| Accuracy | (214 + 113) / 400 | **81.8%** | overall correctness |
| Precision | 214 / (214 + 47) | **82.0%** | of those predicted "Pass", how many really passed? |
| Recall | 214 / (214 + 26) | **89.2%** | of those who really passed, how many did we catch? |
| Specificity | 113 / (113 + 47) | **70.6%** | of those who really failed, how many did we catch? |
| F1 | 2·214 / (2·214 + 47 + 26) | **85.4%** | balance of precision and recall |

**Note:** The school's real goal is to **catch the students who will fail**. So the number to watch in this problem is specificity (70.6%): about 29% of the failing students (47 out of 160) slip through. Which class you call "positive" changes what each metric tells you.

---

## Appendix D: Your turn: experiment

Change one thing, run the cell, and explain the result to your neighbour.

* Remove a column from `columns`. Which one hurts the most?
* Change `max_depth`.
* Change the cut-off in your hand-written rule. Can you beat the model?

```python
columns = ["Study_Hours_Per_Day", "Attendance_Percent", "Assignment_Score", "Previous_Exam_Score"]   # remove one!

my_model = DecisionTreeClassifier(max_depth=4, random_state=42)
my_model.fit(X_train[columns], y_train)
print(my_model.score(X_val[columns], y_val))     # not the test set: that one is used only once
```

---

## Glossary

| Term | Short explanation |
|---|---|
| Machine learning | Methods that learn rules from examples |
| Model | A set of rules found in data |
| Feature | An input of the model |
| Target | The answer the model should predict |
| Classification | Predicting a category |
| Regression | Predicting a number |
| Training (`fit`) | The model finding rules from examples |
| Prediction (`predict`) | A trained model answering for new data |
| Train / Validation / Test | The three roles of the data |
| Accuracy | The share of correct answers |
| Overfitting | Memorising the training data instead of learning the pattern |
| Data leakage | Information that will not be known at prediction time sneaking into the inputs |
| Confusion matrix | A table of right and wrong answers by type |
| Decision tree | A model that can be read as nested `if/else` |
| Max depth | The number of questions in a row |
| Gini | A score that measures how mixed a group is |
