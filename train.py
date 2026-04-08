import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from wordcloud import WordCloud

# Load dataset
data = pd.read_csv("data/spam.csv", encoding='latin-1')
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Encode labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Split
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("static/confusion_matrix.png")
plt.close()

# Generate Word Clouds
print("Generating Word Clouds...")
spam_words = ' '.join(data[data['label'] == 1]['message'].tolist())
ham_words = ' '.join(data[data['label'] == 0]['message'].tolist())

wc_spam = WordCloud(width=600, height=400, background_color='black', max_words=150, colormap='Reds').generate(spam_words)
wc_ham = WordCloud(width=600, height=400, background_color='white', max_words=150, colormap='summer').generate(ham_words)

plt.figure(figsize=(6, 4))
plt.imshow(wc_spam, interpolation='bilinear')
plt.axis("off")
plt.savefig("static/spam_cloud.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(6, 4))
plt.imshow(wc_ham, interpolation='bilinear')
plt.axis("off")
plt.savefig("static/ham_cloud.png", bbox_inches='tight')
plt.close()

# Save model + vectorizer
pickle.dump(model, open("model/spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("Model saved successfully!")