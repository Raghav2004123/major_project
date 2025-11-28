# 📘 Job Fraud Detection with LSTM + LIME + Metrics Visualization
# Dataset: clean_fakejobs.csv (columns: text, fraudlucent)

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import lime
import lime.lime_text
from sklearn.pipeline import make_pipeline
from scikeras.wrappers import KerasClassifier


# ✅ Step 1: Load Dataset
df = pd.read_csv("clean_fakejobs.csv")
df = df.dropna(subset=['text'])
df['fraudulent'] = df['fraudulent'].astype(int)

texts = df['text'].astype(str).values
labels = df['fraudulent'].values

# ✅ Step 2: Preprocess Text
max_words = 8000
max_len = 150

tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

X_train, X_test, y_train, y_test = train_test_split(padded, labels, test_size=0.2, random_state=42)

# ✅ Step 3: Build LSTM Model
def build_model():
    model = Sequential([
        Embedding(max_words, 64, input_length=max_len),
        LSTM(64, dropout=0.3, recurrent_dropout=0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

model = build_model()
history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                    epochs=20, batch_size=64, verbose=1)

# ✅ Step 4: Evaluate Model
y_pred_probs = model.predict(X_test, verbose=0)
y_pred = (y_pred_probs > 0.11).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n📊 PERFORMANCE METRICS:")
print(f"✅ Accuracy : {acc*100:.2f}%")
print(f"🎯 Precision: {prec*100:.2f}%")
print(f"🔁 Recall   : {rec*100:.2f}%")
print(f"💥 F1 Score : {f1*100:.2f}%\n")

print("Detailed Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

# ✅ Step 5: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'r--')
plt.title('ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.show()

# ✅ Step 6: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real','Fake'], yticklabels=['Real','Fake'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ✅ Step 7: LIME Explainability
class_names = ['Real', 'Fake']

def predict_proba(texts):
    seq = tokenizer.texts_to_sequences(texts)
    pad = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')
    preds = model.predict(pad)
    return np.hstack((1 - preds, preds))

explainer = lime.lime_text.LimeTextExplainer(class_names=class_names)

# Sample text to explain
sample_text = """
Job Description
Software Quality Analyst II

Date: Sep 18, 2025
Location: Pune, IN
Company: Bentley Systems
Location: Hybrid - Pune

Position Summary:
Are you ready to start a new journey with a team of energized professionals advancing and connecting the worlds infrastructure? Bentley is looking for you!

We are looking for dynamic, proactive and innovative 'Software Quality Analyst II' reporting to the Software Quality manager to automate Desktop / Web based applications.

Responsibilities:
Prepare Automated Test plans and Test data for Desktop / Web-based applications
Work with development team and product team to implement test plans in Azure DevOps to deliver high quality product releases
Design and Develop automation scripts using Python and automation tools like Selenium, Squish and Test Complete
Perform functional testing for Desktop / Web-based applications
Perform Smoke-Sanity, Regression and Performance testing
Defect reporting, tracking and analysis
Communicate and work effectively and efficiently in a fast-paced and dynamic environment.
This is a full-time role expected to work 40 hours per week, based in our Pune office. This role requires presence at a Bentley Pune office & does not require travel.

Qualifications:
B.E- Computer science/ Information Technology or Equivalent degree with min. 3 years of experience in Software Testing and Automation
Strong working knowledge of Python, Jscript, or any other scripting language
Strong experience with Manual Testing
Strong experience with developing and implementing test plans, QA processes and methodologies
Hands-on experience with Selenium or equivalent open-source Automation tool
Hands-on experience with Test Complete, Squish or similar Desktop product-based Automation tool
Working knowledge of Dev ops Microsoft Azure or Jenkins would be added advantage
Should have good analytical and problem-solving skills.
Should have excellent written and verbal communication skills.
Able to collaborate with developers and various on-site teams to resolve defects and issues.
What We Offer:
A great Team and culture please see our colleague video.
An exciting career as an integral part of a world-leading software company providing solutions for architecture, engineering, and construction - watch this short documentary about how we got our start.
An attractive salary and benefits package.
A commitment to inclusion, belonging and colleague wellbeing through global initiatives and resource groups.
A company committed to making a real difference by advancing the worlds infrastructure for better quality of life, where your contributions help build a more sustainable, connected, and resilient world. Discover our latest user success stories for an insight into our global impact.
About Bentley Systems
Around the world, infrastructure professionals rely on software from Bentley Systems to help them design, build, and operate better and more resilient infrastructure for transportation, water, energy, cities, and more. Founded in 1984 by engineers for engineers, Bentley is the partner of choice for engineering firms and owner-operators worldwide, with software that spans engineering disciplines, industry sectors, and all phases of the infrastructure lifecycle. Through our digital twin solutions, we help infrastructure professionals unlock the value of their data to transform project delivery and asset performance. www.bentley.com

Equal Opportunity Employer:
Bentley is proud to be an equal opportunity employer and considers for employment all qualified applicants without regard to race, color, gender/gender identity, sexual orientation, disability, marital status, religion/belief, national origin, caste, age, or any other characteristic protected by local law or unrelated to job qualifications.

Key Details
Job FunctionIT Software : Software Products & Services
IndustryIT-Hardware/Networking, Telecom
SpecializationQuality Assurance/Testing
QualificationAny Graduate
Employment TypeFull Time
Key Skills
automated test plans python scripting manual testing test automation tools devops knowledge software quality analyst performance testing information technology web based applications test complete jscript qa test data functional testing selenium jenkins software testing
About
Companybentley systems pvt ltd
Websitehttps://www.bentley.com/company/careers/
IndustryTechnology (IT, Telecom, Dot Com etc) (Other Technology Services)
"""
exp = explainer.explain_instance(sample_text, predict_proba, num_features=8)

print("\n🔍 LIME Explanation for the sample text:\n")
for word, weight in exp.as_list():
    print(f"{word:20s} -> {weight:.3f}")

# Prediction for sample text
sample_seq = tokenizer.texts_to_sequences([sample_text])
sample_pad = pad_sequences(sample_seq, maxlen=max_len, padding='post', truncating='post')
pred_label = (model.predict(sample_pad) > 0.5).astype(int)[0][0]
result = "Fake" if pred_label == 1 else "Real"
print(f"\n🧠 Predicted Label: {result}")
