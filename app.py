from flask import Flask, render_template, request, jsonify
import pickle
import re

app = Flask(__name__)

def load_model():
    with open('models/spam_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        email_text = request.form.get('email_text', '')
        if not email_text.strip():
            return jsonify({'error': 'Please enter email text'}), 400

        model, vectorizer = load_model()
        cleaned = preprocess_text(email_text)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        probability = model.predict_proba(vec)[0]

        result = {
            'prediction': 'SPAM 🚨' if prediction == 1 else 'HAM ✅',
            'label': 'spam' if prediction == 1 else 'ham',
            'confidence': f"{max(probability) * 100:.1f}%",
            'spam_prob': f"{probability[1] * 100:.1f}%",
            'ham_prob':  f"{probability[0] * 100:.1f}%"
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)