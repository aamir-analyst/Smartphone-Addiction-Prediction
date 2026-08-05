<p align="center">
  <img src="assets/banner.png" alt="Smartphone Addiction Prediction Banner" width="100%">
</p>

<h1 align="center">
📱 Smartphone Addiction Prediction
</h1>

<p align="center">
An End-to-End Machine Learning Pipeline for Predicting Smartphone Addiction using CatBoost, Feature Engineering, Cross Validation, and Automated Reporting.
</p>

<p align="center">

<img src="https://img.shields.io/badge/Python-3.13+-blue?style=for-the-badge&logo=python">

<img src="https://img.shields.io/badge/CatBoost-ML-yellow?style=for-the-badge">

<img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange?style=for-the-badge">

<img src="https://img.shields.io/badge/Pandas-Data%20Analysis-purple?style=for-the-badge">

<img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-blue?style=for-the-badge">

<img src="https://img.shields.io/badge/Matplotlib-Visualization-red?style=for-the-badge">

<img src="https://img.shields.io/badge/Seaborn-EDA-success?style=for-the-badge">

<img src="https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=for-the-badge&logo=kaggle">

<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge">

</p>

---

# 📖 About The Project

Smartphone addiction has become one of the biggest digital lifestyle challenges in recent years. Excessive smartphone usage can negatively impact productivity, mental health, sleep quality, and overall well-being.

This project presents a complete **Machine Learning Pipeline** capable of predicting whether a person is addicted to smartphones based on behavioral and lifestyle-related features.

The project was developed as part of the **Kaggle Playground Series Season 6 Episode 8** competition and follows an industry-standard modular architecture.

Instead of building only a prediction model, this project implements an end-to-end workflow including:

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Feature Engineering
- Missing Value Handling
- Model Training
- Cross Validation
- Hyperparameter Tuning
- Model Comparison
- Learning Curve Analysis
- Model Evaluation
- Feature Importance Analysis
- Submission File Generation
- Automated Reports
- Logging System

The complete pipeline is reusable, modular, scalable, and follows best practices commonly used in real-world Machine Learning projects.

---

# 🎯 Problem Statement

The objective of this project is to predict whether a user is addicted to smartphones using demographic, behavioral, and smartphone usage features.

The prediction target is:

```
addicted_label
```

Where:

| Label | Meaning |
|--------|----------|
| 0 | Not Addicted |
| 1 | Addicted |

---

# 🏆 Kaggle Competition

**Competition**

Predicting Smartphone Addiction

**Platform**

Kaggle Playground Series

**Season**

Season 6 Episode 8

**Evaluation Metric**

ROC-AUC Score

---

# ✨ Project Highlights

✔ End-to-End Machine Learning Pipeline

✔ Industry Standard Folder Structure

✔ Modular Code Architecture

✔ Automated Logging

✔ Automated Reports

✔ Feature Engineering

✔ Missing Value Handling

✔ Cross Validation

✔ Learning Curve

✔ Hyperparameter Tuning

✔ Model Comparison

✔ Feature Importance

✔ ROC Curve

✔ Confusion Matrix

✔ Submission Generator

✔ Model Saving & Loading

✔ Production Ready Code Structure

---

# 🚀 Key Features

### 📊 Exploratory Data Analysis

- Dataset Overview
- Missing Value Analysis
- Duplicate Analysis
- Target Distribution
- Correlation Analysis
- Numerical Statistics
- Outlier Detection
- Skewness Analysis
- Automatic Report Generation

---

### ⚙ Data Preprocessing

- Mean Imputation
- Median Imputation
- Categorical Imputation
- One Hot Encoding
- Column Transformer
- Scikit-Learn Pipelines

---

### 🧠 Feature Engineering

The project creates multiple custom features including:

- Entertainment Hours
- Productive Hours
- Weekend Difference
- Social Ratio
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

### 🤖 Machine Learning

Implemented Models:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- CatBoost Classifier

---

### 📈 Evaluation

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Learning Curve
- Feature Importance

---

### 📁 Outputs

The project automatically generates:

- Trained Model
- Preprocessor
- Evaluation Report
- Learning Curve Report
- Model Comparison Report
- Feature Importance Report
- Submission Report
- Submission CSV
- Visualization Plots

# 📂 Project Structure

```text
Smartphone-Addiction-Prediction
│
├── assets/
│   ├── banner.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── learning_curve.png
│   └── roc_curve.png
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
├── LICENSE
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/aamir-analyst/Smartphone-Addiction-Prediction.git
```

Move into the project directory

```bash
cd Smartphone-Addiction-Prediction
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

Install all dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Quick Start

Run the complete pipeline using:

```bash
python main.py
```

The pipeline automatically performs:

✔ Dataset Loading

✔ Exploratory Data Analysis

✔ Feature Engineering

✔ Train / Validation Split

✔ Data Preprocessing

✔ Cross Validation

✔ Learning Curve Generation

✔ Model Comparison

✔ Hyperparameter Tuning (Optional)

✔ Final Model Training

✔ Model Evaluation

✔ Feature Importance Analysis

✔ Submission File Generation

✔ Model Saving

✔ Report Generation

---

# 🧠 Machine Learning Pipeline

```
             Dataset
                 │
                 ▼
        Exploratory Data Analysis
                 │
                 ▼
         Feature Engineering
                 │
                 ▼
         Train / Validation Split
                 │
                 ▼
          Data Preprocessing
                 │
                 ▼
          Cross Validation
                 │
                 ▼
        Model Comparison
                 │
                 ▼
     Hyperparameter Tuning
                 │
                 ▼
        Final Model Training
                 │
                 ▼
          Model Evaluation
                 │
                 ▼
       Feature Importance
                 │
                 ▼
        Submission Generation
```

---

# 📊 Dataset Information

The dataset contains demographic and smartphone usage behavior collected for binary classification.

## Training Dataset

| Attribute | Value |
|-----------|-------|
| Rows | 691,369 |
| Columns | 14 |

---

## Test Dataset

| Attribute | Value |
|-----------|-------|
| Rows | 296,302 |
| Columns | 13 |

---

## Target Variable

```text
addicted_label
```

| Value | Meaning |
|-------|----------|
| 0 | Not Addicted |
| 1 | Addicted |

---

# 📋 Features Used

The model uses the following features:

- Age
- Daily Screen Time
- Social Media Hours
- Gaming Hours
- Work / Study Hours
- Sleep Hours
- Notifications Per Day
- App Opens Per Day
- Weekend Screen Time
- Gender
- Stress Level
- Academic Work Impact

Additionally, several engineered features are created to improve predictive performance.

---

# ⚡ Feature Engineering

The project automatically creates multiple derived features such as:

| Feature | Description |
|----------|-------------|
| Entertainment Hours | Social Media + Gaming Hours |
| Productive Hours | Sleep + Work Hours |
| Weekend Difference | Weekend Screen Time − Daily Screen Time |
| Social Ratio | Social Media / Screen Time |
| Gaming Ratio | Gaming / Screen Time |
| Notification Ratio | Notifications / App Opens |
| Sleep Deficit | 24 − Sleep Hours |
| Screen Time Ratio | Weekend / Daily Screen Time |
| Productivity Ratio | Work Hours / Screen Time |
| Entertainment Ratio | Entertainment / Screen Time |
| Sleep Efficiency | Sleep / Screen Time |
| Notifications Per Hour | Notifications / Screen Time |
| App Opens Per Hour | App Opens / Screen Time |

---

# 🔄 Data Preprocessing

The preprocessing pipeline performs:

- Mean Imputation
- Median Imputation
- Most Frequent Imputation
- One-Hot Encoding
- Column Transformation
- Scikit-Learn Pipeline Integration

The same preprocessing pipeline is reused during inference to ensure consistency.

# 📊 Model Performance

The CatBoost Classifier achieved excellent performance on the validation dataset.

| Metric | Score |
|----------|---------:|
| Accuracy | **88.85%** |
| Precision | **91.38%** |
| Recall | **93.07%** |
| F1 Score | **92.22%** |
| ROC-AUC | **95.40%** |

---

# 🏆 Model Comparison

Multiple Machine Learning algorithms were evaluated before selecting the final model.

| Model | Accuracy | ROC-AUC |
|--------|---------:|---------:|
| Logistic Regression | 83.97% | 0.91405 |
| Decision Tree | 85.94% | 0.93213 |
| Random Forest | 86.57% | 0.93868 |
| Extra Trees | 85.30% | 0.93004 |
| 🥇 CatBoost | **88.85%** | **0.95401** |

The **CatBoost Classifier** achieved the highest ROC-AUC score and was selected as the final model.

---

# 📈 Cross Validation

To ensure robustness and reduce overfitting, **5-Fold Stratified Cross Validation** was performed.

| Fold | Accuracy | ROC-AUC | F1 Score |
|-------|---------:|---------:|---------:|
| Fold 1 | 0.8881 | 0.9541 | 0.9219 |
| Fold 2 | 0.8887 | 0.9543 | 0.9224 |
| Fold 3 | 0.8895 | 0.9554 | 0.9229 |
| Fold 4 | 0.8886 | 0.9543 | 0.9222 |
| Fold 5 | 0.8911 | 0.9559 | 0.9239 |

### Mean Performance

| Metric | Value |
|---------|------:|
| Mean Accuracy | **0.8892** |
| Mean ROC-AUC | **0.9548** |
| Mean F1 Score | **0.9227** |

The cross-validation scores demonstrate that the model generalizes consistently across different folds.

---

# 📉 Confusion Matrix

The confusion matrix illustrates the model's classification performance on the validation dataset.

<p align="center">
<img src="assets/confusion_matrix.png" width="80%">
</p>

---

# 📈 ROC Curve

The ROC Curve demonstrates the trade-off between the True Positive Rate (TPR) and False Positive Rate (FPR).

The CatBoost model achieved an excellent ROC-AUC score of **0.954**, indicating strong discriminative capability.

<p align="center">
<img src="assets/roc_curve.png" width="80%">
</p>

---

# 📚 Learning Curve

The learning curve helps analyze bias and variance by comparing training and validation performance.

The curves indicate that the model learns effectively and shows good generalization without significant overfitting.

<p align="center">
<img src="assets/learning_curve.png" width="80%">
</p>

---

# 📌 Feature Importance

Feature importance analysis provides insights into which variables contribute the most to prediction.

The most influential features include:

- Daily Screen Time
- Weekend Screen Time
- Notifications Per Day
- App Opens Per Day
- Social Media Hours
- Social Ratio
- Work / Study Hours

<p align="center">
<img src="assets/feature_importance.png" width="90%">
</p>

---

# 📂 Generated Outputs

After running the pipeline, the following outputs are automatically generated.

### 📊 Reports

- EDA Report
- Evaluation Report
- Learning Curve Report
- Model Comparison Report
- Feature Importance Report
- Submission Report

---

### 📈 Visualizations

- Correlation Heatmap
- Histograms
- Boxplots
- Target Distribution
- Confusion Matrix
- ROC Curve
- Learning Curve
- Feature Importance Plot

---

### 💾 Saved Artifacts

- Trained CatBoost Model
- Preprocessing Pipeline
- Submission CSV

---

# ⚙ Configuration

All configurable parameters are centralized inside:

```text
config/config.py
```

You can easily modify:

- Model Selection
- Random Seed
- Train/Test Split
- CatBoost Parameters
- Cross Validation
- Hyperparameter Tuning
- Output Directories
- File Names

without changing the project source code.

---

# 🛠 Tech Stack

| Category | Technologies |
|-----------|--------------|
| Language | Python |
| Machine Learning | Scikit-Learn, CatBoost |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Environment | Virtual Environment (venv) |
| Version Control | Git & GitHub |
| IDE | VS Code |

# 🚀 Future Improvements

Although the current pipeline provides strong predictive performance, several enhancements can further improve the project.

## Planned Improvements

- [ ] SHAP Explainability
- [ ] Optuna Hyperparameter Optimization
- [ ] LightGBM Integration
- [ ] XGBoost Integration
- [ ] Ensemble Learning
- [ ] MLflow Experiment Tracking
- [ ] FastAPI Deployment
- [ ] Streamlit Web Application
- [ ] Docker Support
- [ ] CI/CD with GitHub Actions
- [ ] Unit Testing
- [ ] Automatic Data Validation
- [ ] Model Monitoring

---

# 🗺️ Project Roadmap

| Version | Status | Description |
|----------|--------|-------------|
| v1.0 | ✅ Completed | End-to-End ML Pipeline |
| v1.1 | 🔄 Planned | SHAP Explainability |
| v1.2 | 🔄 Planned | Optuna Hyperparameter Optimization |
| v1.3 | 🔄 Planned | FastAPI Deployment |
| v1.4 | 🔄 Planned | Streamlit Dashboard |
| v2.0 | 🔄 Planned | Docker + CI/CD + MLflow |

---

# 🤝 Contributing

Contributions are always welcome!

If you'd like to improve this project:

1. Fork the repository
2. Create a new branch

```bash
git checkout -b feature/your-feature
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to GitHub

```bash
git push origin feature/your-feature
```

5. Open a Pull Request

Please ensure that your code follows the existing project structure and coding style.

---

# 📄 License

This project is licensed under the **MIT License**.

See the **LICENSE** file for complete details.

---

# 👨‍💻 Author

## Aamir

**Data Science & Artificial Intelligence Student**

Passionate about:

- Machine Learning
- Artificial Intelligence
- Data Science
- Computer Vision
- Deep Learning
- Large Language Models (LLMs)

**GitHub:** [@aamir-analyst](https://github.com/aamir-analyst)
---

# 🙏 Acknowledgements

Special thanks to:

- Kaggle
- Scikit-Learn
- CatBoost
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Python Community
- Open Source Community

for providing the tools and resources that made this project possible.

---

# ⭐ Support

If you found this project useful:

⭐ Star this repository

🍴 Fork the repository

🐛 Report issues

💡 Suggest new features

🤝 Contribute to the project

---

# 📬 Feedback

If you have any suggestions or feedback, feel free to open an issue on GitHub.

Your feedback is greatly appreciated.

---

# 🌟 Project Summary

✔ End-to-End Machine Learning Pipeline

✔ Modular Project Structure

✔ Automated EDA

✔ Feature Engineering

✔ Data Preprocessing

✔ Cross Validation

✔ Learning Curve Analysis

✔ Model Comparison

✔ Hyperparameter Tuning Support

✔ Model Evaluation

✔ Feature Importance

✔ Submission Generation

✔ Logging System

✔ Report Generation

✔ Production-Ready Folder Structure

✔ Git Version Control

✔ GitHub Portfolio Ready

---

<p align="center">

### ⭐ If you like this project, don't forget to Star the Repository! ⭐

Made with ❤️ by **Aamir**

</p>