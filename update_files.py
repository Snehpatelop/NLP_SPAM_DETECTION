import os

html_content = """<!DOCTYPE html>
<html>
<head>
    <title>AI Spam Detection</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
</head>
<body>

<div class="glass-panel">
    <h1>📩 AI Spam Detection</h1>
    <p class="subtitle">Enter a message below to analyze its probability of being spam or ham.</p>

    <form action="/predict" method="post" id="predictForm">
        <textarea name="message" id="messageBox" placeholder="Type your message here..." required></textarea>
        <button type="submit" id="submitBtn">
            <span id="btnText">Analyze Message</span>
            <div id="spinner" class="spinner hidden"></div>
        </button>
    </form>

    {% if prediction_text %}
        <div class="result-box {% if 'Spam' in prediction_text %}spam-result{% else %}ham-result{% endif %}">
            <h2>{{ prediction_text }}</h2>
            
            <div class="confidence-section">
                <p>Confidence Score: <strong>{{ confidence }}%</strong></p>
                <div class="progress-bar-bg">
                    <div class="progress-bar-fill {{ bar_class }}" style="width: {{ confidence }}%;"></div>
                </div>
            </div>
        </div>
    {% endif %}

    <div class="visuals">
        <div class="grid">
            <div class="card">
                <h4>Model Confusion Matrix</h4>
                <p class="card-desc">Visualizes the False Positive vs True Positive rates.</p>
                <img src="{{ url_for('static', filename='confusion_matrix.png') }}">
            </div>
            <div class="card">
                <h4>Common Spam Words</h4>
                <p class="card-desc">What our AI looks out for.</p>
                <img src="{{ url_for('static', filename='spam_cloud.png') }}" onerror="this.style.display='none'">
            </div>
        </div>
    </div>
</div>

<script>
    document.getElementById('predictForm').addEventListener('submit', function() {
        document.getElementById('btnText').innerText = "Analyzing...";
        document.getElementById('spinner').classList.remove('hidden');
        document.getElementById('submitBtn').classList.add('loading-btn');
    });
</script>

</body>
</html>"""

with open('templates/index.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

css_content = """body {
    margin: 0;
    padding: 0;
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    color: #fff;
    min-height: 100vh;
    display: flex;
    justify-content: center;
    align-items: center;
}

.glass-panel {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-radius: 20px;
    border: 1px solid rgba(255, 255, 255, 0.2);
    box-shadow: 0 15px 35px rgba(0, 0, 0, 0.2);
    padding: 40px;
    width: 90%;
    max-width: 800px;
    text-align: center;
    margin: 40px 0;
}

h1 {
    margin-top: 0;
    font-weight: 800;
    letter-spacing: -0.5px;
    font-size: 2.2rem;
}

.subtitle {
    color: rgba(255, 255, 255, 0.8);
    margin-bottom: 30px;
    font-size: 1.1rem;
}

form {
    display: flex;
    flex-direction: column;
    align-items: center;
}

textarea {
    width: 100%;
    height: 120px;
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.5);
    background: rgba(255, 255, 255, 0.95);
    padding: 15px;
    font-family: 'Inter', sans-serif;
    font-size: 16px;
    color: #333;
    box-sizing: border-box;
    resize: none;
    transition: all 0.3s ease;
}

textarea:focus {
    outline: none;
    border-color: #4CAF50;
    box-shadow: 0 0 12px rgba(76, 175, 80, 0.5);
}

button {
    background: linear-gradient(90deg, #FF416C 0%, #FF4B2B 100%);
    border: none;
    padding: 15px 40px;
    border-radius: 30px;
    color: white;
    font-size: 18px;
    font-weight: 600;
    margin-top: 25px;
    cursor: pointer;
    box-shadow: 0 8px 20px rgba(255, 65, 108, 0.3);
    transition: transform 0.2s, box-shadow 0.2s;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 25px rgba(255, 65, 108, 0.4);
}

button:active {
    transform: translateY(1px);
}

.loading-btn {
    opacity: 0.8;
    pointer-events: none;
}

.spinner {
    border: 3px solid rgba(255,255,255,0.3);
    border-radius: 50%;
    border-top: 3px solid white;
    width: 18px;
    height: 18px;
    animation: spin 1s linear infinite;
    margin-left: 10px;
}

.hidden {
    display: none;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.result-box {
    margin-top: 35px;
    padding: 25px;
    border-radius: 15px;
    background: rgba(0, 0, 0, 0.3);
}

.result-box h2 {
    margin-top: 0;
    font-size: 2rem;
}

.spam-result {
    border-left: 6px solid #FF4B2B;
}

.ham-result {
    border-left: 6px solid #4CAF50;
}

.confidence-section {
    margin-top: 20px;
    text-align: left;
}

.confidence-section p {
    margin-bottom: 8px;
    font-size: 1.1rem;
}

.progress-bar-bg {
    background: rgba(255, 255, 255, 0.2);
    border-radius: 10px;
    height: 14px;
    width: 100%;
    overflow: hidden;
}

.progress-bar-fill {
    height: 100%;
    border-radius: 10px;
    transition: width 1s ease-in-out;
}

.spam-bar {
    background: linear-gradient(90deg, #ff9966, #ff5e62);
}

.ham-bar {
    background: linear-gradient(90deg, #56ab2f, #a8e063);
}

.visuals {
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid rgba(255, 255, 255, 0.2);
}

.grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-top: 20px;
}

.card {
    background: rgba(0, 0, 0, 0.15);
    padding: 15px;
    border-radius: 15px;
    display: flex;
    flex-direction: column;
    align-items: center;
}

.card h4 {
    margin: 5px 0 0 0;
    font-size: 1.2rem;
}

.card-desc {
    font-size: 0.9rem;
    color: rgba(255, 255, 255, 0.7);
    margin-bottom: 15px;
}

.card img {
    width: 100%;
    max-width: 320px;
    border-radius: 10px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.3);
}

@media (max-width: 700px) {
    .grid {
        grid-template-columns: 1fr;
    }
}
"""

with open('static/style.css', 'w', encoding='utf-8') as f:
    f.write(css_content)