# 🎓 Student Performance Classification

A supervised machine learning project that predicts whether a student will pass or fail based on demographic, behavioral, and academic features. The project covers the full pipeline — from EDA and feature engineering to training and evaluating multiple classifiers with ROC-AUC analysis.

---

## 📁 Dataset

- **File:** `Mahmoud_Ibrahim_Student_performance_data.csv`
- **Rows:** 2,392 students
- **Features:** 15 columns covering demographics, study habits, and academic outcomes

| Feature | Description |
|---|---|
| `StudentID` | Unique identifier (dropped before modeling) |
| `Age` | Student age |
| `Gender` | Gender (encoded) |
| `Ethnicity` | Ethnicity group (encoded) |
| `ParentalEducation` | Parental education level (encoded) |
| `StudyTimeWeekly` | Weekly study hours |
| `Absences` | Number of absences |
| `Tutoring` | Whether the student receives tutoring (binary) |
| `ParentalSupport` | Level of parental support (encoded) |
| `Extracurricular` | Participation in extracurricular activities (binary) |
| `Sports` | Participation in sports (binary) |
| `Music` | Participation in music (binary) |
| `Volunteering` | Participation in volunteering (binary) |
| `GPA` | Grade Point Average (used to derive target, then dropped) |
| `GradeClass` | Grade classification |

---

## 🔍 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Data types, shape, and summary statistics
- Null value and duplicate checks
- Box plots for outlier inspection
- Value counts for categorical features (`ParentalEducation`, `Music`, `Volunteering`)

### 2. Feature Engineering
- Binary target variable `final_result` derived from GPA:
  - `1` = Pass (GPA ≥ 2.0)
  - `0` = Fail (GPA < 2.0)
- Dropped `StudentID` (non-informative) and `GPA` (used only to create the target)

### 3. Preprocessing
- 70/30 train/test split (`random_state=42`)
- `StandardScaler` applied to numerical features: `Age`, `Ethnicity`, `ParentalEducation`, `StudyTimeWeekly`, `Absences`, `ParentalSupport`, `GradeClass`
- Binary features left unscaled and concatenated back

### 4. Class Imbalance — SMOTE
- Visualized class distribution before and after resampling
- Applied **SMOTE** (Synthetic Minority Oversampling Technique) on `StudyTimeWeekly` and `Absences` to balance the training set

---

## 🤖 Models Trained

| Model | Notes |
|---|---|
| KNN Classifier | `n_neighbors=5`, unscaled features |
| Logistic Regression | Default solver |
| SVC | Linear kernel, `probability=True` |
| Decision Tree | `max_depth=3` |
| Gaussian Naive Bayes | Default parameters |
| Random Forest | 100 estimators, `random_state=42` |

---

## 📊 Evaluation Metrics

Each model was evaluated using:
- **Accuracy Score**
- **Confusion Matrix**
- **Classification Report** (Precision, Recall, F1-score)
- **ROC-AUC Score** with ROC curve plots

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Libraries:** pandas, NumPy, scikit-learn, imbalanced-learn, Matplotlib, Seaborn

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/mahmoudibrahim55033/<repo-name>.git
   cd <repo-name>
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Launch the notebook:
   ```bash
   jupyter notebook student-EDA.ipynb
   ```

> Make sure `Mahmoud_Ibrahim_Student_performance_data.csv` is in the same directory as the notebook.

---

## 👤 Author

**mahmoudibrahim55033** — [GitHub Profile](https://github.com/mahmoudibrahim55033)
