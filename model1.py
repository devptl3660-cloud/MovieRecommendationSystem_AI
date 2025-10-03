import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from collections import defaultdict
import random
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("preprocessed_reviews_by_review_date_2020_onwards.csv")
print("Dataset loaded successfully.")

# Balance dataset
df_0 = df[df['sentiment'] == 0]
df_1 = df[df['sentiment'] == 1]
df_1_downsampled = df_1.sample(n=len(df_0), random_state=42)
df_balanced = pd.concat([df_0, df_1_downsampled]).sample(frac=1, random_state=42)

# Vectorize using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df_balanced['cleaned_review'])
y = df_balanced['sentiment']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# For final test eval
X_full = vectorizer.transform(df['cleaned_review'])
y_full = df['sentiment']

# Q-learning parameters
alpha = 0.1       # learning rate
gamma = 0.6       # discount factor
epsilon = 0.1     # exploration rate
num_epochs = 10

# Initialize Q-table
q_table = defaultdict(lambda: np.zeros(2))  # 2 actions: [0, 1]

# Train Naive Bayes fallback
nb_model = MultinomialNB(class_prior=[0.5, 0.5])
nb_model.fit(X_train, y_train)

# Train with Q-learning
for epoch in range(num_epochs):
    total_reward = 0
    correct = 0

    for i in range(X_train.shape[0]):
        state = tuple(np.round(X_train[i].toarray()[0], 2))  # Convert sparse vector to tuple for key

        if random.uniform(0, 1) < epsilon:
            action = random.choice([0, 1])
        else:
            action = np.argmax(q_table[state])

        true_label = y_train.iloc[i]
        reward = 1 if action == true_label else (-2 if true_label == 0 else -1)

        next_state = state
        next_max = np.max(q_table[next_state])

        # Q-learning update
        q_table[state][action] = (1 - alpha) * q_table[state][action] + alpha * (reward + gamma * next_max)

        total_reward += reward
        if action == true_label:
            correct += 1

    print(f"\nEpoch {epoch+1}/{num_epochs}")
    print(f"Total reward: {total_reward}")
    print(f"Correct predictions: {correct}/{X_train.shape[0]}")

# Evaluate Q-learning + fallback
correct = 0
predictions = []
q_hits = 0

for i in range(X_full.shape[0]):
    state = tuple(np.round(X_full[i].toarray()[0], 2))
    if state in q_table:
        action = np.argmax(q_table[state])
        q_hits += 1
    else:
        action = nb_model.predict(X_full[i])[0]

    predictions.append(action)
    if action == y_full.iloc[i]:
        correct += 1

print(f"\nQ-table hit rate on test: {q_hits}/{X_full.shape[0]}")
acc = accuracy_score(y_full, predictions)
print(f"\nRL-Enhanced Q-Learning Agent Accuracy on Test Set: {acc}")

print("\nClassification Report:")
print(classification_report(y_full, predictions))

print("\nFinal Accuracy:", round(acc, 4))
cm = confusion_matrix(y_full, predictions)
print("\nConfusion Matrix:")
print(cm)

# Optional: Plot the confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Predicted 0', 'Predicted 1'], yticklabels=['Actual 0', 'Actual 1'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# If using Naive Bayes fallback (which supports probabilities)
if hasattr(nb_model, "predict_proba"):
    probs = nb_model.predict_proba(X_full)[:, 1]  # Get probability for class 1
else:
    # If you're using Q-table only (binary prediction), convert to float
    probs = np.array(predictions, dtype='float')

# Compute ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_full, probs)
roc_auc = auc(fpr, tpr)

# Plot ROC Curve
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.grid()
plt.tight_layout()
plt.show()
