"""
app.py
-------
Rising Waters - Flood Prediction System
Epic 5: Application Building

Setup and Initialization
    - Loads the trained model (models/floods.save) and the fitted
      StandardScaler (models/transform.save) with joblib.

Page Routing
    /            -> home.html        (landing page)
    /predict     -> index.html       (input form, GET) / prediction (POST)
    /chance      -> chance.html      (flood predicted)
    /no_chance   -> no_chance.html   (no flood predicted)

Prediction Logic
    The predict() view receives weather parameters via a POST request,
    assembles them into a DataFrame with the five independent features
    (Temp, Humidity, Cloud_Cover, Annual_Rainfall, Jun_Sep_Rainfall),
    scales them with the saved scaler, and passes them to the saved
    model to generate a prediction.

Run:
    python app.py
Then open:
    http://127.0.0.1:5000/
"""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "floods.save")
SCALER_PATH = os.path.join("models", "transform.save")
FEATURES_PATH = os.path.join("models", "feature_names.save")

FEATURE_NAMES = ["Temp", "Humidity", "Cloud_Cover", "Annual_Rainfall", "Jun_Sep_Rainfall"]

model = None
scaler = None

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    if os.path.exists(FEATURES_PATH):
        FEATURE_NAMES = joblib.load(FEATURES_PATH)
    print("[INFO] Loaded trained model and scaler.")
else:
    print("[WARN] models/floods.save or models/transform.save not found.")
    print("[WARN] Run:  python src/generate_dataset.py  &&  python src/train_models.py")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("index.html")

    if model is None or scaler is None:
        return render_template(
            "index.html",
            error="Model not trained yet. Run the training pipeline first "
                  "(see README.md) and restart the server.",
        )

    try:
        form_values = [float(request.form[name]) for name in FEATURE_NAMES]
    except (KeyError, ValueError):
        return render_template(
            "index.html",
            error="Please fill in all fields with valid numbers.",
        )

    input_df = pd.DataFrame([form_values], columns=FEATURE_NAMES)
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if int(prediction) == 1:
        return redirect(url_for("chance", **dict(zip(FEATURE_NAMES, form_values))))
    else:
        return redirect(url_for("no_chance", **dict(zip(FEATURE_NAMES, form_values))))


@app.route("/chance")
def chance():
    return render_template("chance.html", values=request.args)


@app.route("/no_chance")
def no_chance():
    return render_template("no_chance.html", values=request.args)


if __name__ == "__main__":
    # debug=True gives helpful tracebacks while developing; set FLASK_DEBUG=0
    # (or edit this line) before a production-style run.
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode, use_reloader=False)
