<div align="center">

# 📱 Smartphone Addiction Prediction

### 🚀 End-to-End Machine Learning Pipeline for Smartphone Addiction Classification

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)

![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)

![CatBoost](https://img.shields.io/badge/CatBoost-Classifier-yellow?style=for-the-badge)

![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas)

![NumPy](https://img.shields.io/badge/NumPy-Numerical-blue?style=for-the-badge&logo=numpy)

![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-green?style=for-the-badge)

![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)

</p>

An industry-level Machine Learning project that predicts whether a user is addicted to smartphones based on behavioral and usage patterns.

Designed with a complete production-style pipeline including data preprocessing, feature engineering, exploratory data analysis (EDA), model comparison, cross-validation, hyperparameter tuning, model evaluation, visualization, and Kaggle-ready submission generation.

---

## ⭐ Project Highlights

✔ Industry-Level Project Structure

✔ Modular Python Codebase

✔ Complete Exploratory Data Analysis (EDA)

✔ Advanced Feature Engineering

✔ Data Preprocessing Pipeline

✔ Multiple Machine Learning Models

✔ Cross Validation

✔ Learning Curve Analysis

✔ Model Comparison

✔ Hyperparameter Tuning

✔ Feature Importance Analysis

✔ Professional Logging System

✔ Automatic Report Generation

✔ Visualization Module

✔ Model Saving & Loading

✔ Kaggle Submission Generator

✔ GitHub Portfolio Ready

---

# 📖 Table of Contents

- Project Overview
- Features
- Dataset
- Project Structure
- Machine Learning Pipeline
- Feature Engineering
- Models Used
- Installation
- Usage
- Results
- Generated Outputs
- Future Improvements
- Author

---

# 📌 Project Overview

Smartphone addiction has become a growing concern due to excessive screen time, social media usage, gaming, and notification overload.

The objective of this project is to build an intelligent machine learning system capable of predicting whether a user is addicted to smartphones using behavioral features collected from the dataset.

The project follows an end-to-end machine learning workflow similar to production environments used in real-world data science projects.

---

# ✨ Features

## 📊 Exploratory Data Analysis

- Dataset Overview
- Missing Value Analysis
- Duplicate Analysis
- Target Distribution
- Numerical Statistics
- Correlation Matrix
- Histograms
- Boxplots
- Target vs Features
- Outlier Detection
- Skewness Analysis

---

## ⚙️ Feature Engineering

Custom engineered features include:

- Entertainment Hours
- Productive Hours
- Weekend Difference
- Social Media Ratio
- Gaming Ratio
- Notification Ratio
- Sleep Deficit
- Screen Time Ratio
- Productivity Ratio
- Entertainment Ratio
- Sleep Efficiency
- Notifications Per Hour
- App Opens Per Hour

---

## 🤖 Machine Learning

The project supports multiple models.

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- CatBoost Classifier

Automatic model comparison identifies the best-performing model.

---

## 📈 Evaluation

Performance is evaluated using

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

The project also generates

- Confusion Matrix
- ROC Curve
- Learning Curve
- Feature Importance Plot

---

## 📂 Reports Generated

After every execution the project automatically generates

- EDA Report
- Evaluation Report
- Feature Importance CSV
- Learning Curve Report
- Model Comparison CSV
- Submission Report

---

## 💾 Model Persistence

The trained model and preprocessing pipeline are automatically saved using Joblib.
---

# 📂 Project Structure

```text
Smartphone-Addiction-Prediction/
│
├── config/
│   └── config.py
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── logs/
│
├── models/
│   ├── catboost_model.pkl
│   └── preprocessor.pkl
│
├── outputs/
│   ├── plots/
│   ├── reports/
│   └── submissions/
│
├── src/
│   ├── cross_validation.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── feature_engineering.py
│   ├── feature_importance.py
│   ├── hyperparameter_tuning.py
│   ├── learning_curve.py
│   ├── logger.py
│   ├── model_comparison.py
│   ├── model_saver.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── split_data.py
│   ├── train_model.py
│   ├── utils.py
│   └── visualization.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🏗 Project Architecture

```
                     Dataset
                        │
                        ▼
               Data Loading Module
                        │
                        ▼
             Exploratory Data Analysis
                        │
                        ▼
             Feature Engineering Module
                        │
                        ▼
             Train Validation Split
                        │
                        ▼
                Data Preprocessing
                        │
                        ▼
               Cross Validation
                        │
                        ▼
              Learning Curve Analysis
                        │
                        ▼
              Model Comparison Module
                        │
                        ▼
          Hyperparameter Optimization
                        │
                        ▼
                Final Model Training
                        │
                        ▼
                 Model Evaluation
                        │
                        ▼
            Feature Importance Analysis
                        │
                        ▼
           Save Model & Preprocessor
                        │
                        ▼
          Generate Kaggle Submission
```

---

# 📊 Dataset Information

The dataset consists of smartphone usage behavior collected from users.

## Input Features

| Feature | Description |
|----------|-------------|
| age | Age of user |
| gender | Gender |
| daily_screen_time_hours | Daily screen time |
| social_media_hours | Social media usage |
| gaming_hours | Gaming duration |
| work_study_hours | Productive hours |
| sleep_hours | Sleeping hours |
| notifications_per_day | Notifications received |
| app_opens_per_day | App open frequency |
| weekend_screen_time | Weekend screen time |
| stress_level | Stress level |
| academic_work_impact | Academic impact |

---

## Target Variable

| Label | Meaning |
|--------|----------|
| 0 | Not Addicted |
| 1 | Smartphone Addicted |

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/aamir-analyst/Smartphone-Addiction-Prediction.git
```

Move into project

```bash
cd Smartphone-Addiction-Prediction
```

Create Virtual Environment

Windows

```bash
python -m venv venv
```

Linux / macOS

```bash
python3 -m venv venv
```

Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Run Project

Simply execute

```bash
python main.py
```

The project automatically performs

- Dataset Loading
- EDA
- Feature Engineering
- Data Preprocessing
- Cross Validation
- Learning Curve
- Model Comparison
- Hyperparameter Tuning (Optional)
- Model Training
- Evaluation
- Feature Importance
- Save Model
- Generate Submission

---

# ⚙ Configuration

All project settings can be modified from

```text
config/config.py
```

Available configuration options include

- Model Selection
- CatBoost Parameters
- Random Seed
- Cross Validation Folds
- Hyperparameter Tuning
- Output Paths
- File Names

---

# 📦 Requirements

Core libraries used

- Python 3.10+
- NumPy
- Pandas
- Scikit-Learn
- CatBoost
- Matplotlib
- Seaborn
- Joblib

Install using

```bash
pip install -r requirements.txt
```

---

# 🧩 Main Components

| Module | Purpose |
|---------|---------|
| data_loader.py | Load dataset |
| eda.py | Exploratory Data Analysis |
| feature_engineering.py | Create new features |
| preprocessing.py | Missing value handling & encoding |
| train_model.py | Model training |
| evaluate.py | Model evaluation |
| visualization.py | Generate plots |
| predict.py | Submission generation |
| model_saver.py | Save & load models |
| utils.py | Common utility functions |
| logger.py | Logging configuration |

---

# 📊 Model Performance

After comparing multiple machine learning models, **CatBoost Classifier** achieved the best overall performance on the validation dataset.

## 🏆 Best Model

| Model | ROC-AUC |
|-------|--------:|
| **CatBoost Classifier** | **0.95401** |

---

# 📈 Final Evaluation Metrics

| Metric | Score |
|---------|------:|
| Accuracy | **88.85%** |
| Precision | **91.38%** |
| Recall | **93.07%** |
| F1 Score | **92.22%** |
| ROC-AUC | **95.40%** |

---

# 📋 Classification Report

| Class | Precision | Recall | F1-Score |
|-------|----------:|-------:|---------:|
| Not Addicted (0) | 0.82 | 0.79 | 0.80 |
| Addicted (1) | 0.91 | 0.93 | 0.92 |

Overall Accuracy

```
0.88853
```

Validation Samples

```
138,274
```

---

# 🏆 Models Compared

The project automatically trains and compares multiple machine learning algorithms.

| Model | Description |
|---------|------------|
| Logistic Regression | Linear baseline classifier |
| Decision Tree | Tree-based model |
| Random Forest | Ensemble bagging model |
| Extra Trees | Extremely randomized trees |
| CatBoost | Gradient Boosting (Best Model) |

The best model is selected automatically based on the **ROC-AUC Score**.

---

# 📈 Cross Validation

The project performs **5-Fold Stratified Cross Validation** to ensure the model generalizes well on unseen data.

The average validation performance remained consistent across all folds, indicating a stable and reliable model.

---

# 📉 Learning Curve Analysis

Learning Curve analysis is generated automatically to visualize:

- Training Performance
- Validation Performance
- Underfitting Detection
- Overfitting Detection

Generated Output

```
outputs/plots/learning_curve.png
```

---

# 📊 Feature Importance

The project automatically generates feature importance after training.

Top important features include:

- Daily Screen Time
- Weekend Screen Time
- Notifications Per Day
- App Opens Per Day
- Social Media Hours
- Gaming Hours
- Sleep Deficit
- Entertainment Hours

Generated Files

```
outputs/plots/feature_importance.png

outputs/reports/feature_importance.csv
```

---

# 📈 Visualizations

The project automatically creates professional visualizations.

## Generated Charts

- Correlation Heatmap
- Histograms
- Boxplots
- Target Distribution
- Confusion Matrix
- ROC Curve
- Learning Curve
- Feature Importance
- Model Comparison

Generated Location

```
outputs/plots/
```

---

# 📄 Reports

Every execution automatically generates detailed reports.

```
outputs/reports/

├── eda_report.txt
├── evaluation_report.txt
├── feature_importance.csv
├── learning_curve.txt
├── model_comparison.csv
├── submission_report.txt
```

---

# 📦 Saved Models

The project automatically saves

```
models/

├── catboost_model.pkl

├── preprocessor.pkl
```

---

# 📁 Generated Submission

A Kaggle-ready submission file is generated automatically.

```
outputs/submissions/

submission.csv
```

---

# 🚀 Future Improvements

The following enhancements are planned for future versions.

- SHAP Explainability
- Optuna Hyperparameter Tuning
- MLflow Experiment Tracking
- LightGBM Integration
- XGBoost Integration
- FastAPI Deployment
- Streamlit Dashboard
- Docker Support
- CI/CD Pipeline
- Unit Testing
- Model Monitoring
- Ensemble Learning
- Stacking Models

---

# 🛠 Tech Stack

## Programming Language

- Python

## Data Processing

- Pandas
- NumPy

## Machine Learning

- Scikit-Learn
- CatBoost

## Visualization

- Matplotlib
- Seaborn

## Utilities

- Joblib
- Logging

---

# 🎯 Key Features

- End-to-End ML Pipeline
- Modular Codebase
- Industry-Level Folder Structure
- Automatic Logging
- Automatic Report Generation
- Model Comparison
- Hyperparameter Tuning
- Learning Curve Analysis
- Feature Importance
- Kaggle Submission Generator
- Production Ready

---

# 👨‍💻 Author

## Aamir

**B.Sc. Data Science & Artificial Intelligence**

Passionate about

- Machine Learning
- Artificial Intelligence
- Data Science
- Deep Learning
- Large Language Models (LLMs)

GitHub

https://github.com/aamir-analyst

---

# ⭐ Support

If you found this project useful,

please consider giving this repository a ⭐ on GitHub.

It helps support the project and motivates future development.

---

# 📄 License

This project is licensed under the **MIT License**.

See the LICENSE file for more information.

---

<div align="center">

## ⭐ Thank You for Visiting ⭐

Made with ❤️ using Python, Scikit-Learn and CatBoost.

</div>