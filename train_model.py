"""
Email Spam Classifier - Model Training Script
"""

import pandas as pd
import numpy as np
import pickle
import os
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
from nltk.corpus import stopwords
import re

# Sample Dataset
data = {
    'label': ['spam','ham','spam','ham','spam','ham','spam','ham','spam','ham',
               'spam','ham','spam','ham','spam','ham','spam','ham','spam','ham'],
    'message': [
        "Congratulations! You won a FREE iPhone. Click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your bank account has been compromised. Verify now!",
        "Can you send me the project report by Friday?",
        "WIN $1000 cash prize! You have been selected. Reply YES to claim.",
        "Mom, I'll be home late tonight. Don't wait for me.",
        "Get cheap Viagra online! Best prices guaranteed!",
        "The meeting has been rescheduled to 3 PM tomorrow.",
        "You have been pre-approved for a $50,000 loan. No credit check!",
        "Please review the attached document and let me know your thoughts.",
        "FREE entry to win a luxury cruise! Limited time offer!",
        "I'll pick up the kids from school today.",
        "Make money from home! Earn $500/day. No experience needed!",
        "Can you help me with the homework assignment?",
        "Your subscription is about to expire. Renew now for 80% off!",
        "Happy Birthday! Hope you have a wonderful day!",
        "Click here to unsubscribe or you will be charged $99/month.",
        "Let's grab coffee this weekend. What do you think?",
        "Congratulations, you are our lucky winner! Claim your prize today!",
        "I am running 10 minutes late. See you soon!"
    ]
}

df = pd.DataFrame(data)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

df['cleaned'] = df['message'].apply(preprocess_text)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

print("Dataset Overview:")
print(df['label'].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label_num'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

os.makedirs('models', exist_ok=True)
with open('models/spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('models/vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Model saved successfully!")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
print("Confusion matrix saved!")