!pip install pandas scikit-learn matplotlib seaborn nltk joblib


import pandas as pd
import numpy as np
import re
import string
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import joblib

nltk.download('stopwords')
from nltk.corpus import stopwords

# ----------- Load and Parse Data ----------- #
def parse_line(line):
    parts = line.strip().split(" ::: ")
    if len(parts) == 4:
        return {'id': parts[0], 'title': parts[1], 'genre': parts[2], 'plot': parts[3]}
    return None

with open("train_data.txt", "r", encoding="utf-8") as f:
    parsed_data = [parse_line(line) for line in f if parse_line(line)]

df = pd.DataFrame(parsed_data)

# ----------- Preprocess Text ----------- #
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

df['clean_plot'] = df['plot'].apply(clean_text)

# ----------- TF-IDF Vectorization ----------- #
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_plot'])
y = df['genre']

# ----------- Train-Test Split ----------- #
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------- Train and Evaluate Models ----------- #

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(class_weight='balanced')
}

for name, model in models.items():
    print(f"\nTraining model: {name}")
    
    # Cross-validation for model evaluation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    # Train the model on the training set
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Classification Report
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

    # ROC Curve and AUC (One-vs-Rest approach for Multiclass)
    y_pred_prob = model.decision_function(X_test) if hasattr(model, "decision_function") else model.predict_proba(X_test)

    # One-vs-Rest ROC curve for each class
    for i in range(len(model.classes_)):
        fpr, tpr, _ = roc_curve(y_test == model.classes_[i], y_pred_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve for {model.classes_[i]} (area = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {name} (One-vs-Rest)')
    plt.legend(loc='lower right')
    plt.show()

# ----------- Hyperparameter Tuning ----------- #

# GridSearch for Logistic Regression (Example: tuning 'C' value)
param_grid = {'C': [0.1, 1, 10, 100]}
grid_search = GridSearchCV(LogisticRegression(max_iter=1000, class_weight='balanced'), param_grid, cv=5)
grid_search.fit(X_train, y_train)
print(f"Best Parameters for Logistic Regression: {grid_search.best_params_}")

# ----------- Save Model ----------- #
best_model = grid_search.best_estimator_  # Use best model from grid search
joblib.dump(best_model, "best_logistic_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
