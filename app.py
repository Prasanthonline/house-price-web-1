from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import joblib

app = Flask(__name__)

# Load model (compile=False for prediction only)
model = tf.keras.models.load_model("house_price_model.keras", compile=False)
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        # Get values from the new form input names
        lotarea = float(request.form["lotarea"])
        grlivarea = float(request.form["grlivarea"])
        bedrooms = int(request.form["bedrooms"])
        fullbath = int(request.form["fullbath"])
        halfbath = int(request.form["halfbath"])

        # Combine features (adjust order based on your training)
        X = np.array([[grlivarea, bedrooms, fullbath, halfbath, lotarea]])
        X_scaled = scaler.transform(X)

        # Make prediction
        prediction = model.predict(X_scaled)[0][0]
        prediction = round(prediction, 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
