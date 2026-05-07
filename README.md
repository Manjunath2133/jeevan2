# JEEVAN: EEG Eye State Classification & Clinical Analysis System

A full-stack Machine Learning application built with Django and Scikit-learn to classify human eye states (Open/Closed) using 14-channel EEG signal data, integrated with demographic and clinical health parameters.

## 🚀 Key Features
- **Multi-Algorithm Comparison**: Real-time performance analysis of Random Forest, SVM, KNN, and Logistic Regression.
- **Data-Driven Insights**: Combines raw EEG signals with 20+ clinical attributes (Age, Fatigue, Hemoglobin, etc.).
- **Advanced Preprocessing**: Automated outlier removal (artifact rejection) for high-accuracy brain signal analysis.
- **Premium Dashboard**: Modern, glassmorphic UI with dark mode and responsive diagnostic forms.
- **Secure Authentication**: Built-in User registration, login, and session management.

## 🛠️ Technical Stack
- **Backend**: Python, Django 6.0+
- **Machine Learning**: Scikit-learn, Pandas, NumPy, Joblib
- **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism design)
- **Database**: SQLite3

## 📊 Dataset Overview
The system processes **14,980 records** across four categories:
1.  **EEG Channels**: 14 electrodes (Standard 10-20 system).
2.  **Demographics**: Age, Gender, Income, Lifestyle.
3.  **Clinical Symptoms**: Fatigue, Bone Pain, Vision Issues, etc.
4.  **Laboratory Values**: Hemoglobin, Calcium, Vitamins (A, B, C, D).

## 📈 Performance Results (Tuned)
| Algorithm | Accuracy | Status |
| :--- | :--- | :--- |
| **Random Forest** | **86.0%** | Best for BCI |
| **SVM (RBF Kernel)** | **85.1%** | Highly Accurate |
| **KNN** | **67.8%** | Baseline |
| **Logistic Regression** | **66.6%** | Baseline |

## ⚙️ Installation & Setup

### 1. Clone & Setup Environment
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install django scikit-learn pandas numpy joblib
```

### 2. Data Preparation & Training
```bash
# Synthesize clinical data and clean outliers
python prepare_data.py
python clean_data.py

# Train and save ML models
python train_models.py
```

### 3. Launch Web Application
```bash
# Run database migrations
python manage.py migrate

# Start the Django server
python manage.py runserver
```
Access the app at `http://127.0.0.1:8000/`.

## 📂 Project Structure
- `accounts/`: User authentication system.
- `predictor/`: Main diagnostic engine and dashboard.
- `models/`: Serialized ML pipelines (.joblib).
- `static/`: Premium CSS and assets.
- `templates/`: HTML components and layouts.
- `prepare_data.py`: Dataset synthesis script.
- `clean_data.py`: EEG artifact removal script.
- `train_models.py`: ML training and evaluation script.

---
**Developed for the BCI Analysis Assignment - 2026**
