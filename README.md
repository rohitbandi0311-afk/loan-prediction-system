# Loan Prediction System

<div align="center">

  <h2>🏦 LOAN PREDICTION & DATA ANALYSIS</h2>
  <p><b>From understanding applicant data to building an interactive loan prediction model.</b></p>
  <p>
    <img src="https://img.shields.io/badge/Python-Data%20Science-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/Scikit--learn-Logistic%20Regression-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
    <img src="https://img.shields.io/badge/Project-Academic%20Review-16845B?style=for-the-badge" alt="Academic project" />
  </p>
  <p>
    <img src="https://img.shields.io/badge/Dataset-4%2C269%20records-16845B?style=flat-square" alt="4269 records" />
    <img src="https://img.shields.io/badge/Model-11%20input%20features-6D5CE8?style=flat-square" alt="11 input features" />
    <img src="https://img.shields.io/badge/Status-Student%20Project-3977C3?style=flat-square" alt="Student project" />
  </p>

</div>

---

## Overview

The **Loan Prediction System** is an academic data-analysis and machine-learning project. It explores a loan-application dataset, studies patterns in applicant and financial information, and provides an interactive application that uses a Logistic Regression model to predict a loan status from user-entered details.

The project is organised into two connected stages:

- **Review 1 — Data Analysis:** dataset understanding, data cleaning, exploratory data analysis (EDA), visualisation, and pattern identification.
- **Review 2 — Machine Learning Application:** feature preparation, categorical encoding, Logistic Regression training, model evaluation, and a Streamlit interface for predictions.

## What the application does

- Accepts applicant and financial details through a web form.
- Validates key inputs such as credit score, loan term, and non-negative financial values.
- Prepares the input using the same feature order used by the model.
- Predicts the model's loan-status class and its predicted-class probability.
- Displays model information and evaluation metrics in the sidebar.
- Loads a compatible saved model when available; otherwise, trains from the project CSV dataset.

> **Important:** This is an educational machine-learning demonstration. Its output is a model prediction, not a real bank decision, loan offer, or guarantee of approval.

## Project workflow

```mermaid
flowchart TD
    A[Loan application dataset] --> B[Data cleaning and validation]
    B --> C[Exploratory data analysis]
    C --> D[Visualisation and pattern analysis]
    D --> E[Feature preparation and encoding]
    E --> F[Stratified train-test split]
    F --> G[Logistic Regression model]
    G --> H[Model evaluation]
    H --> I[Streamlit applicant form]
    I --> J[Prediction and probability]
```

## Dataset

The project dataset contains **4,269 loan application records and 13 columns**. It includes applicant details, income, loan information, CIBIL score, asset values, and loan status.

The dataset is available in the repository as `LoanApproval.csv` and `data/LoanApproval.csv`.

### Analysis performed in Review 1

- Dataset structure and data-type inspection
- Missing-value and duplicate checks
- Descriptive statistics
- Loan-status distribution
- Credit-group analysis
- Self-employment analysis
- Income and loan-amount analysis
- Correlation analysis and heatmap
- Data visualisations using Matplotlib and Seaborn

## Machine-learning pipeline — Review 2

The application follows the project's Review-2 Logistic Regression pipeline:

1. Renames `cibil_score` to `credit_score`.
2. Removes duplicate rows and excludes `loan_id` from model inputs.
3. Encodes education, self-employment, and loan status.
4. Uses the following 11 input features in their defined order.
5. Splits the data using a stratified 80:20 train-test split with `random_state=42`.
6. Trains `LogisticRegression(max_iter=1000, random_state=42)` without feature scaling.
7. Evaluates the test predictions using accuracy, precision, recall, F1 score, and a confusion matrix.

### Model input features

| # | Feature |
|--:|---|
| 1 | Number of dependents |
| 2 | Education |
| 3 | Self-employed |
| 4 | Annual income |
| 5 | Loan amount |
| 6 | Loan term |
| 7 | Credit score / CIBIL score |
| 8 | Residential asset value |
| 9 | Commercial asset value |
| 10 | Luxury asset value |
| 11 | Bank asset value |

## Technology stack

| Area | Tools |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | Scikit-learn — Logistic Regression |
| Model persistence | Joblib |
| Web application | Streamlit |
| Notebook environment | Google Colab / Jupyter |
| Testing | Pytest |

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/rohitbandi0311-afk/loan-prediction-system.git
cd loan-prediction-system
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the environment's Python executable directly in the next step.

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start the application

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (normally `http://localhost:8501`).

## Run tests

```bash
python -m pytest -q
```

## Repository structure

```text
loan-prediction-system/
├── .devcontainer/       # Development container configuration
├── .streamlit/          # Streamlit app theme/configuration
├── data/                # Dataset documentation and data copy
├── docs/                # Project summary
├── model/               # Saved model bundle
├── notebooks/           # Notebook documentation
├── presentation/        # Review-1 presentation
├── LoanApproval.csv     # Project dataset
├── app.py               # Streamlit user interface
├── loan_logic.py        # Data preparation, training and prediction
├── test_app.py          # Application/model smoke tests
└── requirements.txt     # Python dependencies
```

## Deployment

The app is configured for deployment through [Streamlit Community Cloud](https://share.streamlit.io/):

1. Sign in with GitHub.
2. Create a new app and select this repository.
3. Choose the `main` branch.
4. Set the main file path to `app.py`.
5. Deploy the application.

The current application does not require secrets for its documented local workflow.

## Team

- **B. Rohith** — 25B11DS045
- **Ali Raza Hasan** — 25B11DS016
- **K. Anand Sai** — 25B11DS286
- **Vishnu Vardhan** — 25B11DS212

## Academic information

| Detail | Information |
|---|---|
| University | Aditya University |
| Course | Data Analysis Essentials |
| Project | Loan Prediction System |
| Reviews | Review 1 — Data Analysis; Review 2 — Machine Learning Application |

## Limitations and responsible use

- Predictions depend on the dataset and the model trained from it.
- A test-set evaluation does not establish real-world banking performance.
- The model is not a substitute for a lender's eligibility checks or professional financial advice.
- Do not use this academic prototype to make actual lending decisions.

---

<div align="center">
  <b>Learn from data. Build with purpose. Improve with every iteration.</b><br/>
  <sub>Created as an academic learning project by Team Loan Prediction System.</sub>
</div>
