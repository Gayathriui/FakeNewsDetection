from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

html = """
<h2>Fake News Detector</h2>
<form method="post">
    <textarea name="news" rows="5" cols="50"></textarea><br><br>
    <input type="submit" value="Predict">
</form>
{% if prediction %}
<h3>Prediction: {{ prediction }}</h3>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    if request.method == "POST":
        news = request.form["news"]
        vector = vectorizer.transform([news])
        result = model.predict(vector)[0]
        prediction = "Fake News ❌" if result == 1 else "Real News ✅"
    return render_template_string(html, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
