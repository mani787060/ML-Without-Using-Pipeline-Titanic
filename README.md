# 🚢 Machine Learning Without Using Pipelines – Titanic Dataset

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Preprocessing-orange)
![Dataset](https://img.shields.io/badge/Dataset-Titanic-green)
![Workflow](https://img.shields.io/badge/Workflow-Manual%20Preprocessing-red)

A hands-on Machine Learning project demonstrating how to build a preprocessing workflow **without using Scikit-learn's Pipeline or ColumnTransformer**.

This project uses the Titanic dataset to explore the individual steps involved in preparing raw data for Machine Learning, including missing-value imputation, categorical encoding, feature scaling, train-test splitting, and feature combination.

The main objective is to understand what happens behind the scenes when preprocessing operations are performed manually.

---

## 📌 Project Overview

Machine Learning models generally require numerical and properly prepared input data. However, real-world datasets often contain missing values, categorical variables, irrelevant columns, and features with different numerical scales.

Scikit-learn provides tools such as `Pipeline` and `ColumnTransformer` to automate these operations.

Before using those tools, it is important to understand how each preprocessing step works independently.

This project demonstrates a manual approach in which individual transformations are applied separately and their outputs are combined to prepare the final feature matrix.

### Why Without Pipelines?

The project focuses on understanding:

- How individual preprocessing objects work.
- How training and testing data should be handled.
- How missing values can be imputed manually.
- How categorical variables are converted into numerical features.
- How numerical features are standardized.
- How separately transformed arrays can be combined.
- Why manual preprocessing requires careful management of feature order and data consistency.

---

## 🎯 Project Objectives

- Understand the complete Machine Learning preprocessing workflow.
- Learn manual handling of numerical and categorical features.
- Handle missing values using statistical imputation.
- Apply One-Hot Encoding to categorical variables.
- Standardize numerical features using `StandardScaler`.
- Understand the importance of train-test splitting before fitting transformations.
- Learn how to combine transformed arrays using NumPy.
- Understand the limitations of manual preprocessing.
- Build a foundation for learning `Pipeline` and `ColumnTransformer`.

---

## 📂 Repository Structure

```text
ML-Without-Using-Pipeline-Titanic/
│
├── ML-Without-Using-Pipeline-Titanic.ipynb
├── Titanic-Dataset.csv
└── README.md
```

---

## 📊 Dataset Information

**Dataset:** `Titanic-Dataset.csv`

The Titanic dataset contains passenger information that can be used to explore survival prediction as a binary classification problem.

### Important Features

| Feature | Description | Type |
|---|---|---|
| `PassengerId` | Unique passenger identifier | Numerical |
| `Pclass` | Passenger ticket class | Numerical/Categorical |
| `Name` | Passenger name | Text |
| `Sex` | Passenger gender | Categorical |
| `Age` | Passenger age | Numerical |
| `SibSp` | Number of siblings or spouses aboard | Numerical |
| `Parch` | Number of parents or children aboard | Numerical |
| `Ticket` | Ticket identifier | Text |
| `Fare` | Ticket fare | Numerical |
| `Cabin` | Cabin information | Categorical |
| `Embarked` | Port of embarkation | Categorical |

**Target column:** `Survived`

- `0` – Did not survive
- `1` – Survived

The notebook focuses on selected features for demonstrating manual preprocessing.

---

## ⚙️ Manual Preprocessing Workflow

### 1. Data Cleaning and Feature Selection

The first step is to inspect the dataset and identify features that require preprocessing.

Columns such as `PassengerId`, `Name`, and `Ticket` may be excluded from the selected feature set in this demonstration.

The objective is to focus on useful input features and prepare them for subsequent transformations.

### 2. Train-Test Split

The dataset is divided into training and testing subsets before fitting preprocessing transformations.

This is an important step because statistics used for imputation and scaling should be learned from the training data only.

Using the complete dataset to calculate these statistics before splitting can introduce data leakage.

### 3. Handling Missing Values

Missing values can prevent Machine Learning algorithms from processing the dataset correctly.

The project demonstrates statistical imputation:

- **Age:** Missing values are handled using the median calculated from the training data.
- **Embarked:** Missing values are handled using the most frequent category from the training data.

The calculated values are then applied to the corresponding training and testing features.

### 4. Categorical Feature Encoding

Machine Learning algorithms generally require numerical inputs.

Categorical features such as `Sex` and `Embarked` are converted into numerical representations using Scikit-learn's `OneHotEncoder`.

The configuration:

```python
OneHotEncoder(
    drop='first',
    sparse_output=False
)
```

The `drop='first'` option removes one category from each encoded feature group.

This can help avoid perfect multicollinearity in suitable linear-model settings.

### 5. Numerical Feature Scaling

Numerical features such as `Age` and `Fare` can have different ranges.

The project uses `StandardScaler` to standardize numerical features.

The transformation follows:

\[
z = \frac{x-\mu}{\sigma}
\]

Where:

- \(x\) = Original feature value
- \(\mu\) = Mean learned from the training data
- \(\sigma\) = Standard deviation learned from the training data
- \(z\) = Standardized feature value

The scaler is fitted on training data and used to transform both training and testing data.

### 6. Combining Transformed Features

After preprocessing, numerical and categorical features exist as separate transformed arrays.

These arrays need to be combined before passing them to a Machine Learning estimator.

NumPy's `hstack()` can combine the arrays horizontally:

```python
np.hstack((numerical_features, categorical_features))
```

Care must be taken to maintain the same row order and compatible dimensions across all arrays.

### 7. Model Training and Evaluation

The final transformed feature matrix can be passed to a classification algorithm.

The project explores the connection between manual preprocessing and downstream classification models, including Decision Tree and Random Forest approaches as described in the notebook workflow.

The important learning objective is understanding how the prepared feature matrix becomes the input to model training.

---

## 🧠 Core Concepts Explained

| Concept | Purpose |
|---|---|
| Train-Test Split | Separates training and evaluation data |
| Median Imputation | Handles missing numerical values |
| Mode Imputation | Handles missing categorical values |
| One-Hot Encoding | Converts categories into numerical features |
| `drop='first'` | Drops one encoded category |
| Standardization | Places numerical features on a comparable scale |
| `np.hstack()` | Combines separately transformed arrays |
| Data Leakage | Prevents information from evaluation data entering training |

---

## ⚠️ Challenges of Manual Preprocessing

Manual preprocessing is useful for learning, but it introduces several maintenance challenges.

**1. Repetitive Code**

Every transformation must be defined and applied separately.

**2. Feature Order Management**

The order of transformed columns must remain consistent between training and testing.

**3. Data Leakage Risk**

Fitting an imputer, encoder, or scaler before the train-test split can expose information from the evaluation data.

**4. Array Shape Management**

Different transformations can produce different numbers of columns. Combining them requires compatible dimensions.

**5. Difficult Maintenance**

Adding or removing features may require changes across multiple preprocessing steps.

These challenges explain why Scikit-learn provides reusable tools such as `Pipeline` and `ColumnTransformer`.

---

## 🔍 Manual Preprocessing vs Pipeline

| Aspect | Manual Preprocessing | Pipeline |
|---|---|---|
| Transformation | Individual operations | Organized sequence |
| Code maintenance | More manual effort | Easier to maintain |
| Reusability | Requires additional handling | Highly reusable |
| Feature management | Must be tracked carefully | More structured |
| Leakage prevention | Requires manual discipline | Helps enforce correct fitting workflow |
| Integration with models | Manual combination | Direct estimator integration |

**Important:** Manual preprocessing is not inherently incorrect. It simply requires more care to maintain consistency and prevent leakage.

---

## 💻 Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical computation and array operations
- **Scikit-learn** – Preprocessing and Machine Learning
- **Jupyter Notebook** – Interactive development environment

### Important Scikit-learn Components

- `train_test_split`
- `SimpleImputer` / statistical imputation
- `OneHotEncoder`
- `StandardScaler`
- Classification estimators

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/ML-Without-Using-Pipeline-Titanic.git
```

### 2. Navigate to the Project

```bash
cd ML-Without-Using-Pipeline-Titanic
```

### 3. Install Dependencies

```bash
pip install numpy pandas scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the Titanic notebook and execute the cells sequentially to understand each preprocessing operation.

---

## 📚 Key Learning Outcomes

By completing this project, you can understand:

- How to prepare raw data for Machine Learning.
- Why train-test splitting should happen before fitting transformations.
- How to handle missing values using training-set statistics.
- How One-Hot Encoding works.
- Why numerical features may require standardization.
- How to combine separately transformed feature arrays.
- How data leakage can affect model evaluation.
- Why automated preprocessing workflows are useful.

---

## 🔮 Future Improvements

Possible extensions to this project include:

- Rebuilding the same workflow using `Pipeline`.
- Applying `ColumnTransformer` to numerical and categorical features.
- Comparing manual preprocessing with automated preprocessing.
- Experimenting with different imputation strategies.
- Adding cross-validation.
- Comparing classification models using appropriate evaluation metrics.

---

## 🧠 Conclusion

This project demonstrates the fundamental operations involved in preparing a dataset for Machine Learning without relying on automated pipeline orchestration.

By manually performing imputation, categorical encoding, numerical scaling, and array combination, the project helps develop a clearer understanding of how preprocessing works internally.

Although pipelines are generally more maintainable for larger projects, understanding manual preprocessing is valuable because it builds the foundation needed to use Scikit-learn's advanced preprocessing tools effectively.

---

**Author:** [Mani Ratan](https://github.com/mani787060)

**Repository:** [ML Without Using Pipeline – Titanic](https://github.com/mani787060/ML-Without-Using-Pipeline-Titanic)
