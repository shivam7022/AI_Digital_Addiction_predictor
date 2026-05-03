from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

app = Flask(__name__)

# --- Load or Train Model at Startup ---
MODEL_PATH = 'model.pkl'
FEATURES_PATH = 'feature_names.pkl'

if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH):
    print("Loading existing model from disk...")
    rf_model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    print("Model loaded successfully!")
else:
    print("No saved model found. Training model...")
    df = pd.read_csv('digital_addiction_dataset.csv')
    df['Sleep_Hours'] = df['Sleep_Hours'].fillna(df['Sleep_Hours'].median())
    df['Screen_Time_Hours'] = df['Screen_Time_Hours'].clip(upper=18)
    target_mapping = {'Low': 0, 'Moderate': 1, 'High': 2}
    df['Addiction_Level'] = df['Addiction_Level'].map(target_mapping)
    X = df.drop('Addiction_Level', axis=1)
    y = df['Addiction_Level']

    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X, y)
    feature_names = X.columns

    # Save model and feature names for future use
    joblib.dump(rf_model, MODEL_PATH)
    joblib.dump(feature_names, FEATURES_PATH)
    print("Model trained and saved successfully!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        age = float(request.form['age'])
        screen_time = float(request.form['screen_time'])
        social_media = float(request.form['social_media'])
        gaming = float(request.form['gaming'])
        sleep_hours = float(request.form['sleep_hours'])
        anxiety = float(request.form['anxiety'])
        notifications = float(request.form['notifications'])
        
        # Calculate derived productivity exactly as in notebook
        productivity = max(0.0, screen_time - social_media - gaming)
        
        input_data = pd.DataFrame([[
            age, screen_time, social_media, gaming, productivity, sleep_hours, notifications, anxiety
        ]], columns=feature_names)
        
        prediction = int(rf_model.predict(input_data)[0])
        probabilities = rf_model.predict_proba(input_data)[0]
        
        result_map = {0: 'Low Risk 🟢', 1: 'Moderate Risk 🟡', 2: 'High Risk 🔴'}
        messages = {
            0: 'Your digital habits look healthy. Keep up the good work balancing screen time with offline activities!',
            1: 'You are at moderate risk. Consider taking more screen breaks and setting limits on social media or gaming.',
            2: 'High risk of digital addiction detected. Your screen time and associated anxiety levels are concerning. Initiate a digital detox.'
        }
        tips = {
            0: [
                {'icon': '✅', 'title': 'Maintain Screen Limits', 'desc': 'Keep your daily screen time under 6 hours. Use phone settings to track usage.'},
                {'icon': '🧘', 'title': 'Stay Mindful', 'desc': 'Practice 10 minutes of mindfulness or meditation daily to stay mentally balanced.'},
                {'icon': '🏃', 'title': 'Keep Moving', 'desc': 'At least 30 minutes of physical activity per day keeps digital fatigue at bay.'},
                {'icon': '😴', 'title': 'Protect Your Sleep', 'desc': 'Avoid screens 1 hour before bed. Your current sleep pattern is good — protect it.'}
            ],
            1: [
                {'icon': '⏱️', 'title': 'Use the 20-20-20 Rule', 'desc': 'Every 20 minutes, look at something 20 feet away for 20 seconds to reduce eye and mental strain.'},
                {'icon': '📵', 'title': 'Set App Time Limits', 'desc': 'Use built-in screen time tools (iOS/Android) to cap social media to under 1.5 hrs/day.'},
                {'icon': '🔕', 'title': 'Reduce Notifications', 'desc': 'Turn off non-essential notifications. Constant pings increase anxiety and screen dependency.'},
                {'icon': '📖', 'title': 'Replace with Offline Hobbies', 'desc': 'Dedicate 30 mins daily to reading, journaling, or a physical hobby to rewire your habits.'},
                {'icon': '🌙', 'title': 'Digital Sunset', 'desc': 'Stop all screens by 9 PM. Use a physical alarm clock instead of your phone.'}
            ],
            2: [
                {'icon': '🚨', 'title': 'Start a Digital Detox', 'desc': 'Begin with a 24-hour no-social-media challenge. Gradually extend to weekends offline.'},
                {'icon': '🧠', 'title': 'Seek Professional Help', 'desc': 'Consider speaking to a counselor or therapist specializing in behavioral addiction.'},
                {'icon': '👨‍👩‍👧', 'title': 'Involve Family & Friends', 'desc': 'Share your goals with loved ones. Accountability partners increase success rates by 65%.'},
                {'icon': '📴', 'title': 'Phone-Free Zones', 'desc': 'Declare your bedroom, dining table, and bathroom as no-phone zones immediately.'},
                {'icon': '🏋️', 'title': 'Physical Activity is Key', 'desc': 'Exercise triggers dopamine naturally. Replace screen cravings with a 20-min walk or workout.'},
                {'icon': '📝', 'title': 'Track Your Progress', 'desc': 'Keep a daily journal of screen time. Seeing your reduction over time is a powerful motivator.'}
            ]
        }

        return jsonify({
            'success': True,
            'prediction': result_map[prediction],
            'message': messages[prediction],
            'prob_low': round(float(probabilities[0]) * 100, 1),
            'prob_mod': round(float(probabilities[1]) * 100, 1),
            'prob_high': round(float(probabilities[2]) * 100, 1),
            'tips': tips[prediction],
            'risk_level': prediction
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # run on port 5000
    app.run(debug=True, port=5000)
