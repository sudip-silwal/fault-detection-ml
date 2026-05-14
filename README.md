# 🔧 Industrial Equipment Fault Detection System Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)
![Status](https://img.shields.io/badge/Status-Complete-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> **MSc Data Science Dissertation Project — London South Bank University (2024–2025)**  
> Achieved Merit | End-to-end ML pipeline for predictive maintenance and anomaly detection

---

## 📋 Project Overview

This project develops an intelligent fault detection system for industrial equipment using Python-based machine learning. The system analyses real-time sensor data — including temperature, pressure, vibration, and humidity — to predict equipment failures before they occur, enabling proactive maintenance and reducing costly downtime.

The system classifies equipment status into four operational states:
- ✅ **NORMAL** — No maintenance needed
- 👁️ **MONITOR** — Possible developing issue
- ⚠️ **WARNING** — Schedule maintenance soon
- 🚨 **CRITICAL** — Immediate maintenance required

---

## 🎯 Key Results

| Model | Accuracy | ROC AUC |
|---|---|---|
| Random Forest | **94%+** | High |
| Gradient Boosting | Competitive | High |
| Neural Network | Competitive | High |
| SVM | Competitive | High |

- **Best performing model:** Random Forest / Gradient Boosting
- **Dataset:** Industrial equipment sensor readings with faulty/non-faulty labels
- **Class imbalance handled:** SMOTE (Synthetic Minority Over-sampling Technique)

---

## 🗂️ Project Structure

```
fault-detection-ml/
│
├── FAULT_DETECTION_SYSTEM_USING_PYTHON_BASED.ipynb  # Main notebook
├── equipment_anomaly_data.csv                        # Dataset
├── fault_detection_model.pkl                         # Trained model
├── fault_detection_preprocessor.pkl                  # Preprocessor
│
├── visualisations/
│   ├── feature_importance.png                        # Feature importance chart
│   ├── random_forest_confusion_matrix.png            # RF confusion matrix
│   ├── gradient_boosting_confusion_matrix.png        # GB confusion matrix
│   ├── neural_network_confusion_matrix.png           # NN confusion matrix
│   ├── svm_confusion_matrix.png                      # SVM confusion matrix
│   ├── random_forest_curves.png                      # RF ROC curves
│   ├── gradient_boosting_curves.png                  # GB ROC curves
│   └── svm_curves.png                                # SVM ROC curves
│
└── README.md
```

---

## 🔬 Methodology

### 1. Data Loading & Exploration
- Loaded industrial sensor dataset with equipment readings
- Performed exploratory data analysis (EDA)
- Analysed class distribution and feature relationships
- Identified and handled outliers using IQR method

### 2. Data Preprocessing
- Separated numerical features: `temperature`, `pressure`, `vibration`, `humidity`
- Separated categorical features: `equipment type`, `location`
- Applied `StandardScaler` to numerical features
- Applied `OneHotEncoder` to categorical features
- Used `ColumnTransformer` pipeline for clean preprocessing
- Applied **SMOTE** to handle class imbalance

### 3. Model Training & Evaluation
Trained and compared four machine learning models:
- **Random Forest Classifier**
- **Gradient Boosting Classifier**
- **Support Vector Machine (SVM)**
- **Neural Network (MLP Classifier)**

Each model evaluated using:
- Accuracy Score
- ROC AUC Score
- Confusion Matrix
- Precision-Recall Curves
- Classification Report

### 4. Feature Importance Analysis
- Extracted feature importances from tree-based models
- Visualised top contributing sensor readings to fault prediction

### 5. Fault Prediction Function
Built a real-time prediction function that:
- Takes live sensor readings as input
- Returns fault probability percentage
- Classifies equipment status (NORMAL / MONITOR / WARNING / CRITICAL)

### 6. Model Export
- Exported trained model and preprocessor as `.pkl` files
- Ready for deployment to embedded devices or production systems

---

## 🚀 How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

### Run the Notebook
```bash
jupyter notebook FAULT_DETECTION_SYSTEM_USING_PYTHON_BASED.ipynb
```

### Use the Prediction Function
```python
result = predict_fault(
    temperature=150.0,
    pressure=25.0,
    vibration=0.8,
    humidity=40.0,
    equipment='Turbine',
    location='London'
)

print(result)
# Output:
# {
#   'fault_detected': True,
#   'fault_probability': 87.5,
#   'status': 'CRITICAL - Immediate maintenance required'
# }
```

---

## 📊 Sample Visualisations

### Feature Importance
Shows which sensor readings most strongly predict equipment faults.

### Confusion Matrices
Visual breakdown of true positives, false positives, true negatives and false negatives for each model.

### ROC Curves
Model performance curves showing the trade-off between sensitivity and specificity.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.8+ | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning models and pipelines |
| Matplotlib & Seaborn | Data visualisation |
| Imbalanced-learn | SMOTE for class imbalance |
| Joblib | Model serialisation and export |
| Jupyter Notebook | Development environment |

---

## 💡 Real-World Applications

This system has direct applications in:
- **Manufacturing** — Detecting machinery faults before breakdown
- **Energy sector** — Monitoring turbines, compressors and pumps
- **Water utilities** — Predictive maintenance of pumping stations
- **Infrastructure** — Asset management and operational efficiency

---

## 👤 Author

**Sudip Silwal**  
MSc Data Science — London South Bank University  
📧 sudipsilwal112@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/sudipsilwal)  
🐙 [GitHub](https://github.com/sudip-silwal)

---

## 📄 License

This project is licensed under the MIT License — see the LICENSE file for details.

---

*This project was developed as part of an MSc Data Science dissertation at London South Bank University, 2024–2025.*
