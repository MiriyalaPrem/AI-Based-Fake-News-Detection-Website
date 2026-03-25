import os
from flask import Flask, render_template, request, jsonify
import pickle
import re
import string

# -------------------------------
# ✅ CLEAN TEXT FUNCTION (IMPORTANT)
# -------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------------
# Flask Setup
# -------------------------------
base_dir = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__,
            template_folder=os.path.join(base_dir, "templates"),
            static_folder=os.path.join(base_dir, "static"))

# -------------------------------
# Load Model
# -------------------------------
model_path = os.path.join(base_dir, "model.pkl")
vectorizer_path = os.path.join(base_dir, "vectorizer.pkl")

model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        message = request.form.get("message")

        print(name, email, message)  # or save/send email

    return render_template("contact.html")

@app.route("/detector", methods=["GET", "POST"])
def detector():
    result = ""
    confidence = None   # ✅ initialize

    if request.method == "POST":
        text = request.form["news"]

        # Step 1: Check length
        if len(text.split()) < 20:
            result = "⚠️ Please enter at least 20 words (long news)"
            return render_template("detector.html", result=result, confidence=confidence)

        # Step 2: Clean text
        text = clean_text(text)

        # Step 3: Vectorize
        vec = vectorizer.transform([text])

        # Step 4: Predict
        prediction = model.predict(vec)[0]
        prob = model.predict_proba(vec).max()
        confidence = round(prob * 100, 2)

        if prediction == 1:
            result = f"✅ Real News"
        else:
            result = f"🚨 Fake News"

    return render_template("detector.html", result=result, confidence=confidence)
@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_msg = data["message"].lower()
    news = data.get("news", "").lower()
    result = data.get("result", "")

    # 🔥 Rule-based smart chatbot
    if "why" in user_msg:
        if "fake" in result.lower():
            reply = "🚨 This news is likely fake because it may contain exaggerated claims, emotional language, or lacks reliable sources."
        else:
            reply = "✅ This news appears real because it follows proper news structure, neutral tone, and resembles verified reporting."

    elif "how" in user_msg:
        reply = "🤖 The system uses Machine Learning (TF-IDF + Logistic Regression) to analyze patterns in news text and classify it."

    elif "confidence" in user_msg:
        reply = "📊 Confidence score indicates how certain the model is about its prediction."

    elif "source" in user_msg:
        reply = "🔍 Always verify news from trusted sources like official news websites or verified media."

    else:
        reply = "💡 Try asking: 'Why is this fake?', 'How does it work?', or 'What is confidence?'"

    return jsonify({"reply": reply})

# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)