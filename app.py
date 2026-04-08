from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = vectorizer.transform([message])
    prediction = model.predict(data)[0]
    
    # Calculate confidence score
    proba = model.predict_proba(data)[0]
    confidence = round(max(proba) * 100, 2)

    # Extract words the model actually interpreted (ignoring stop words/punctuation)
    feature_names = vectorizer.get_feature_names_out()
    nonzero_indices = data[0].nonzero()[1]
    interpreted_words = [feature_names[i] for i in nonzero_indices]

    result = "Spam 🚫" if prediction == 1 else "Ham ✅"
    bar_class = "spam-bar" if prediction == 1 else "ham-bar"
    
    return render_template('index.html', prediction_text=result, confidence=confidence, bar_class=bar_class, interpreted_words=interpreted_words)

if __name__ == "__main__":
    app.run(debug=True)