"""Flask app for Parkinson's disease screening from voice biomarkers."""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
app = Flask(__name__)
model = joblib.load(BASE / "model.pkl")
METRICS = json.loads((BASE / "metrics.json").read_text())
FEATURES = METRICS["feature_names"]  # the exact column order the model was trained on

# Plain-language labels, grouped the way the acoustic measures are usually described.
GROUPS = [
    ("Pitch", "Fundamental frequency of the sustained vowel.", [
        ("MDVP:Fo(Hz)", "Average pitch", "Hz"),
        ("MDVP:Fhi(Hz)", "Highest pitch", "Hz"),
        ("MDVP:Flo(Hz)", "Lowest pitch", "Hz"),
    ]),
    ("Jitter", "Cycle-to-cycle variation in pitch.", [
        ("MDVP:Jitter(%)", "Jitter", "%"),
        ("MDVP:Jitter(Abs)", "Absolute jitter", "s"),
        ("MDVP:RAP", "Relative average perturbation", ""),
        ("MDVP:PPQ", "5-point perturbation quotient", ""),
        ("Jitter:DDP", "Difference of differences", ""),
    ]),
    ("Shimmer", "Cycle-to-cycle variation in loudness.", [
        ("MDVP:Shimmer", "Shimmer", ""),
        ("MDVP:Shimmer(dB)", "Shimmer", "dB"),
        ("Shimmer:APQ3", "3-point amplitude quotient", ""),
        ("Shimmer:APQ5", "5-point amplitude quotient", ""),
        ("MDVP:APQ", "11-point amplitude quotient", ""),
        ("Shimmer:DDA", "Difference of differences", ""),
    ]),
    ("Noise", "How much breathiness and noise sits in the tone.", [
        ("NHR", "Noise-to-harmonics ratio", ""),
        ("HNR", "Harmonics-to-noise ratio", "dB"),
    ]),
    ("Nonlinear dynamics", "Complexity and irregularity of the voice signal.", [
        ("RPDE", "Recurrence period density entropy", ""),
        ("DFA", "Detrended fluctuation analysis", ""),
        ("spread1", "Pitch spread 1", ""),
        ("spread2", "Pitch spread 2", ""),
        ("D2", "Correlation dimension", ""),
        ("PPE", "Pitch period entropy", ""),
    ]),
]
assert sorted(f for _, _, fs in GROUPS for f, _, _ in fs) == sorted(FEATURES)


def build_reference():
    """Per-feature ranges and class medians, plus held-out recordings to try."""
    df = pd.read_csv(BASE / "parkinsons.csv")
    y = df["status"].astype(int).values
    stats = {}
    for f in FEATURES:
        col = df[f]
        stats[f] = {
            "min": float(col.min()),
            "max": float(col.max()),
            "healthy": float(col[y == 0].median()),
            "pd": float(col[y == 1].median()),
        }
    # Same split as train.py, so these recordings were never seen during training.
    _, test_idx = train_test_split(
        np.arange(len(df)), test_size=METRICS["test_size"], stratify=y,
        random_state=METRICS["seed"],
    )
    samples = [
        {
            "id": df.loc[i, "name"],
            "label": int(y[i]),
            "values": {f: float(df.loc[i, f]) for f in FEATURES},
        }
        for i in sorted(test_idx)
    ]
    return stats, samples


STATS, SAMPLES = build_reference()


def run_model(raw):
    """Validate a mapping of feature -> value and return the model's verdict."""
    values, missing, invalid = [], [], []
    for f in FEATURES:
        v = raw.get(f)
        if v is None or str(v).strip() == "":
            missing.append(f)
            continue
        try:
            x = float(v)
            if not math.isfinite(x):
                raise ValueError
            values.append(x)
        except (TypeError, ValueError):
            invalid.append(f)
    if missing or invalid:
        parts = []
        if missing:
            parts.append(f"{len(missing)} value(s) missing: {', '.join(missing)}")
        if invalid:
            parts.append(f"not a number: {', '.join(invalid)}")
        return None, "Fill in every field with a number. " + "; ".join(parts) + "."

    X = np.array([values])
    label = int(model.predict(X)[0])
    margin = float(model.decision_function(X)[0])  # signed distance to the SVM boundary
    return {
        "label": label,
        "verdict": "Parkinson's pattern detected" if label == 1 else "No Parkinson's pattern detected",
        "margin": round(margin, 3),
    }, None


def page(**ctx):
    return render_template(
        "index.html", groups=GROUPS, stats=STATS, samples=SAMPLES,
        metrics=METRICS, **ctx,
    )


@app.route("/")
def home():
    return page(values={})


@app.route("/predict", methods=["POST"])
def predict():
    """No-JavaScript fallback: posts the form and re-renders the page."""
    result, error = run_model(request.form)
    return page(values=request.form, result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    result, error = run_model(payload.get("features", payload))
    if error:
        return jsonify({"error": error}), 400
    return jsonify(result)


@app.route("/healthz")
def healthz():
    return "ok"


if __name__ == "__main__":
    app.run(debug=True)
