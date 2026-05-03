# AI Digital Addiction Predictor 🧠📱

An AI-powered web application and machine learning analysis project designed to predict and analyze digital addiction levels based on behavioral patterns, screen time, and lifestyle factors.

## 🌟 Overview

The **AI Digital Addiction Predictor** uses machine learning (Random Forest Classification) to categorize users into 'Low', 'Moderate', or 'High' risk levels for digital addiction. It provides immediate feedback and actionable, personalized tips to help users manage their screen time, improve sleep, and reduce anxiety.

The project includes two main components:
1. **Machine Learning Pipeline**: A comprehensive Jupyter Notebook containing data generation, cleaning, exploratory data analysis (EDA), and supervised/unsupervised learning models.
2. **Web Application**: A Flask-based interactive web interface with a beautiful glassmorphic UI where users can input their habits and receive real-time AI predictions.

## ✨ Features

- **Real-time Prediction**: Instantly assesses digital addiction risk based on user inputs.
- **Personalized Feedback**: Delivers customized tips and action plans based on the predicted risk level.
- **Dynamic Glassmorphism UI**: A modern, visually stunning frontend built with HTML/CSS and JavaScript.
- **Robust ML Backend**: Uses a trained Random Forest model (`model.pkl`) for accurate classification.
- **Comprehensive Analysis Notebook**: Detailed steps from data synthesis to model evaluation (SVM, Logistic Regression, Random Forest, K-Means Clustering).

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed.

### Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/shivam7022/AI_Digital_Addiction_predictor.git
   cd AI_Digital_Addiction_predictor
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

1. Start the Flask server:
   ```bash
   python flask_app.py
   ```
   *(Note: The app will automatically train and save the model on the first run if `model.pkl` is not found, using the provided dataset).*

2. Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

## 📂 Project Structure

- `flask_app.py`: The main Flask application backend.
- `templates/index.html`: The frontend UI with styling and interactive logic.
- `setup_project.py`: Script to generate the synthetic dataset and the Jupyter Notebook.
- `Digital_Addiction_Analysis.ipynb`: The core data science and machine learning notebook.
- `digital_addiction_dataset.csv`: The generated dataset used for training.
- `model.pkl` & `feature_names.pkl`: The serialized Random Forest model and its required features.
- `requirements.txt`: Python dependencies.

## 🛠️ Built With

- **Backend**: Python, Flask
- **Machine Learning**: Scikit-Learn, Pandas, NumPy, Joblib
- **Frontend**: HTML5, Vanilla CSS (Glassmorphism design), JavaScript
- **Data Visualization**: Matplotlib, Seaborn

## 📄 License

This project is open-source and available for educational purposes.
