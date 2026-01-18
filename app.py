from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/best_diabetes_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    features = np.array([[
        float(request.form["pregnancies"]),
        float(request.form["glucose"]),
        float(request.form["blood_pressure"]),
        float(request.form["skin_thickness"]),
        float(request.form["insulin"]),
        float(request.form["bmi"]),
        float(request.form["dpf"]),
        float(request.form["age"])
    ]])

    prediction = model.predict(features)[0]

    if prediction == 1:
        result = "Diabetic"
        label = "positive"
    else:
        result = "Non-Diabetic"
        label = "negative"

    return render_template(
        "index.html",
        prediction_text=result,
        label=label
    )

if __name__ == "__main__":
    app.run(debug=True)
