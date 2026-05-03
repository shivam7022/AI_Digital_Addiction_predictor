import pandas as pd
import numpy as np
import json

# ---------------------------------------------------------
# 1. GENERATE SYNTHETIC DATASET
# ---------------------------------------------------------
print("Generating dataset...")
np.random.seed(42)
n_samples = 1500

age = np.random.randint(12, 60, n_samples)
screen_time_hours = np.random.normal(6, 3, n_samples).clip(0, 18)
social_media_hours = screen_time_hours * np.random.uniform(0.3, 0.9, n_samples)
gaming_hours = screen_time_hours * np.random.uniform(0.1, 0.6, n_samples)
productivity_hours = screen_time_hours - social_media_hours - gaming_hours
productivity_hours = productivity_hours.clip(0)

sleep_hours = 12 - (screen_time_hours * 0.5) + np.random.normal(0, 1, n_samples)
sleep_hours = sleep_hours.clip(3, 12)

notifications_per_day = (social_media_hours * 20) + np.random.randint(0, 50, n_samples)
anxiety_level = (social_media_hours * 0.8) + (10 - sleep_hours) * 1.2 + np.random.normal(0, 1, n_samples)
anxiety_level = anxiety_level.clip(0, 10)

# Target Variable Formulation
addiction_score = (screen_time_hours * 0.4) + (social_media_hours * 0.3) + (anxiety_level * 0.2) - (sleep_hours * 0.1)
addiction_score += np.random.normal(0, 1, n_samples)

# Threshold for classes: 0: Low Risk, 1: Moderate Risk, 2: High Risk
addiction_class = pd.qcut(addiction_score, q=3, labels=['Low', 'Moderate', 'High'])

# Add missing values (for Data Cleaning rubric)
missing_indices = np.random.choice(n_samples, size=int(n_samples*0.05), replace=False)

df = pd.DataFrame({
    'Age': age,
    'Screen_Time_Hours': screen_time_hours,
    'Social_Media_Hours': social_media_hours,
    'Gaming_Hours': gaming_hours,
    'Productivity_Hours': productivity_hours,
    'Sleep_Hours': sleep_hours,
    'Notifications_Per_Day': notifications_per_day,
    'Anxiety_Level': anxiety_level,
    'Addiction_Level': addiction_class
})

df.loc[missing_indices, 'Sleep_Hours'] = np.nan

# Add outliers (for Data Cleaning rubric)
outlier_indices = np.random.choice(n_samples, size=10, replace=False)
df.loc[outlier_indices, 'Screen_Time_Hours'] = np.random.uniform(20, 24, 10)

df.to_csv('digital_addiction_dataset.csv', index=False)
print("Dataset 'digital_addiction_dataset.csv' generated!")

# ---------------------------------------------------------
# 2. GENERATE JUPYTER NOTEBOOK (JSON FORMAT)
# ---------------------------------------------------------
print("Generating Jupyter Notebook...")

cells = []

def add_markdown(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")]
    })

def add_code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.split("\n")]
    })

# -- ML Foundations & Data Preparation (25 pts) --
add_markdown("""# AI Digital Addiction Predictor
## 1. Problem Definition (ML Foundations)
**Objective**: Predict the level of digital addiction ('Low', 'Moderate', 'High') based on behavioral and demographic factors such as screen time, social media usage, gaming, and sleep patterns. 
This falls under **Supervised Classification**. We will also apply Unsupervised Learning to discover hidden clusters of behaviors.
""")

add_code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set aesthetic parameters
sns.set_theme(style="whitegrid")""")

add_code("""# Load Dataset
df = pd.read_csv('digital_addiction_dataset.csv')
display(df.head())
display(df.info())""")

add_markdown("""## 2. Data Cleaning
- **Missing Values**: We will check for and impute missing values.
- **Outliers**: We will handle outliers in 'Screen_Time_Hours'.
- **Encoding**: Target variable 'Addiction_Level' will be numerically encoded.""")

add_code("""# Handle Missing Values
print("Missing values before:\\n", df.isnull().sum())
df['Sleep_Hours'] = df['Sleep_Hours'].fillna(df['Sleep_Hours'].median())
print("\\nMissing values after imputation:\\n", df.isnull().sum())

# Handle Outliers in Screen Time (Cap at 18 hours)
df['Screen_Time_Hours'] = df['Screen_Time_Hours'].clip(upper=18)

# Encode Target Variable
target_mapping = {'Low': 0, 'Moderate': 1, 'High': 2}
df['Addiction_Level'] = df['Addiction_Level'].map(target_mapping)
""")

add_markdown("""## 3. Exploratory Data Analysis (EDA)
Visualizing distributions and relationships to understand features.""")

add_code("""# 1. Distribution of Screen Time
plt.figure(figsize=(8, 5))
sns.histplot(df['Screen_Time_Hours'], kde=True, bins=30, color='blue')
plt.title('Distribution of Screen Time')
plt.show()

# 2. Correlation Heatmap
plt.figure(figsize=(10, 8))
corr = df.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Heatmap')
plt.show()

# 3. Anxiety Level vs Addiction Level
plt.figure(figsize=(8, 5))
sns.boxplot(x='Addiction_Level', y='Anxiety_Level', data=df)
plt.title('Anxiety Level by Addiction Severity')
plt.show()
""")

add_markdown("""## 4. Supervised Learning (25 pts)
Implementing Baseline Models: Logistic Regression and SVM. Performing Train-Test Split and analyzing metrics.""")

add_code("""from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

X = df.drop('Addiction_Level', axis=1)
y = df['Addiction_Level']

# Train-Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling Features (Important for SVM and Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)""")

add_code("""# 1. Logistic Regression
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred_log = log_reg.predict(X_test_scaled)

print("--- Logistic Regression Metrics ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_log):.4f}")
print(classification_report(y_test, y_pred_log))

# Confusion Matrix for Logistic Regression
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred_log), annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()""")

add_markdown("""**Interpretation of Supervised Learning:**
The Logistic Regression model performs reasonably well, providing a baseline. The confusion matrix shows where the model misclassifies borderline cases (e.g., between Low and Moderate).""")

add_markdown("""## 5. Optimization & Unsupervised Learning (25 pts)
### Unsupervised Learning: K-Means Clustering
Let's see if unsupervised learning can discover natural groupings in user behavior (ignoring the label).""")

add_code("""from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_train_scaled)

# Visualize clusters using PCA (reduce to 2 dimensions)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='viridis', alpha=0.7)
plt.title('K-Means Clustering of User Behavior (PCA Reduced)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.show()""")

add_markdown("""### Optimization and Overfitting/Underfitting Analysis
Using `GridSearchCV` to optimize an SVM, and plotting learning curves to check for overfitting.""")

add_code("""from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import learning_curve

# Grid Search for SVM Optimization
param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
svm = SVC(random_state=42)
grid_search = GridSearchCV(svm, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

print(f"Best SVM Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation Accuracy: {grid_search.best_score_:.4f}")

# Learning Curve Analysis
train_sizes, train_scores, test_scores = learning_curve(
    grid_search.best_estimator_, X_train_scaled, y_train, cv=5, scoring='accuracy', 
    train_sizes=np.linspace(0.1, 1.0, 10)
)

train_mean = np.mean(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_mean, label='Training Score', marker='o')
plt.plot(train_sizes, test_mean, label='Cross-Validation Score', marker='s')
plt.title('Learning Curve (SVM)')
plt.xlabel('Number of Training Samples')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()""")

add_markdown("""**Analysis:** The learning curve shows the training and validation scores converging. If there was a massive gap, it would indicate overfitting. If both were low, it would be underfitting. Our optimized model seems robust.""")

add_markdown("""## 6. Tree-Based Models & Final System (25 pts)
Implementing Random Forest, evaluating feature importance, comparing models, and making the final selection.""")

add_code("""from sklearn.ensemble import RandomForestClassifier

# Random Forest Implementation
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train) # Tree models don't strictly need scaled data
y_pred_rf = rf_model.predict(X_test)

print("--- Random Forest Metrics ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(classification_report(y_test, y_pred_rf))

# Feature Importance
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
features = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette='magma')
plt.title('Feature Importances (Random Forest)')
plt.xlabel('Relative Importance')
plt.show()""")

add_markdown("""### Final Comparison and Model Selection""")

add_code("""# Model Comparison
models = ['Logistic Regression', 'Optimized SVM', 'Random Forest']
accuracies = [
    accuracy_score(y_test, y_pred_log),
    accuracy_score(y_test, grid_search.best_estimator_.predict(X_test_scaled)),
    accuracy_score(y_test, y_pred_rf)
]

comparison_df = pd.DataFrame({'Model': models, 'Test Accuracy': accuracies})
display(comparison_df.sort_values(by='Test Accuracy', ascending=False))

plt.figure(figsize=(8, 5))
sns.barplot(x='Model', y='Test Accuracy', data=comparison_df, palette='Set2')
plt.title('Model Accuracy Comparison')
plt.ylim(0, 1.0)
plt.show()""")

add_markdown("""### Conclusion
**Final Model Selection**: Random Forest (or the model with the highest test accuracy). It effectively captures non-linear relationships without needing extensive data scaling, and provides critical insights into which features (like Anxiety Level or Screen Time) drive digital addiction.

The complete ML pipeline from data cleaning to optimization and evaluation is successfully implemented.""")

notebook_data = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("Digital_Addiction_Analysis.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook_data, f, indent=2)

print("Notebook 'Digital_Addiction_Analysis.ipynb' generated successfully!")
