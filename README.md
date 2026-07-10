# 🛒 Customer Purchase Prediction using Neural Network from Scratch

## 📌 Overview

This project predicts whether a customer will purchase a product by implementing an **Artificial Neural Network (ANN)** from scratch using **NumPy**. The project demonstrates the complete machine learning workflow, from data preprocessing and exploratory data analysis (EDA) to model training and evaluation.

The project focuses on:

- 🧹 Data Preprocessing
- 📊 Exploratory Data Analysis (EDA)
- 🧠 Neural Network from Scratch
- 📈 Model Performance Evaluation
- ⚖️ Comparison with Scikit-learn's MLPClassifier

---

## 📊 Dataset

**File:** `customer_purchase_prediction_dataset.csv`

The dataset includes:

- Customer Name
- Age
- Gender
- City
- Monthly Salary
- Spending Score
- Purchased Product (Target)

---

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## 📂 Project Structure

```bash
Customer_Purchase_Prediction/
│── Dataset/
│   └── customer_purchase_prediction_dataset.csv
│
│── Notebook/
│   └── Customer_purchase_prediction.ipynb
│
│── src/
│   └── customer_purchase_prediction.py
│
│── images/
│
│── requirements.txt
│── README.md
│── .gitignore
```

---

## 🔍 Project Workflow

### 📊 Exploratory Data Analysis (EDA)

- Customer Age Distribution
- Gender Distribution
- City Distribution
- Monthly Salary Distribution
- Spending Score Distribution
- Purchased Product Distribution
- Correlation Heatmap

---

### 🧠 Neural Network Implementation

- Artificial Neural Network implemented from scratch
- Leaky ReLU Activation Function
- Forward Propagation
- Backpropagation
- Gradient Descent Optimization

---

### 📈 Model Evaluation

The model was evaluated using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Training Loss Curve

---

### ⚖️ Model Comparison

Performance comparison between:

- Neural Network (From Scratch)
- Scikit-learn MLPClassifier

| Model | Accuracy |
|--------|----------|
| Neural Network (From Scratch) | **87%** |
| MLPClassifier | **86%** |

---

## 📊 Visualizations

The project includes:

- Age Distribution
- Gender Distribution
- Purchased Product Distribution
- City Distribution
- Monthly Salary Distribution
- Spending Score Distribution
- Correlation Heatmap
- Training Loss Curve
- Confusion Matrix

---

## 🧠 Key Learnings

- Built an Artificial Neural Network from scratch using NumPy.
- Implemented Leaky ReLU activation and Backpropagation.
- Performed complete data preprocessing and feature normalization.
- Compared a custom neural network with Scikit-learn's MLPClassifier.
- Gained practical understanding of neural network fundamentals.

---

## ⚠️ Limitations

- Fixed weight initialization was used.
- Single hidden layer architecture.
- Limited hyperparameter tuning.
- Performance depends on dataset quality and feature selection.

---

## 🎯 Conclusion

A Neural Network was successfully implemented from scratch to predict customer purchases. The model achieved **87% accuracy** and produced performance comparable to Scikit-learn's **MLPClassifier**, demonstrating a solid understanding of neural network fundamentals, data preprocessing, and model evaluation.

---

## 🚀 How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```bash
Notebook/Customer_purchase_prediction.ipynb
```

---

## 👨‍💻 Author

**Sukalyan Adak**

B.Tech CSE (AI & ML)

Interested in Artificial Intelligence, Machine Learning, and Data Science.

---

⭐ If you found this project useful, consider giving it a star!