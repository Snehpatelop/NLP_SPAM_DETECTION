from flask import Flask, render_template, request
import json
import os
import pickle

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "news_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

DEFAULT_LABEL_MAP = {
    "1": "World",
    "2": "Sports",
    "3": "Business",
    "4": "Sci/Tech",
}

SAMPLE_NEWS = [
    {
        "label": "World",
        "text": "UN officials said peace talks will resume next week after regional leaders agreed to a temporary ceasefire near the border.",
    },
    {
        "label": "Sports",
        "text": "The home side scored in stoppage time to win the championship final after a tense 90-minute match.",
    },
    {
        "label": "Business",
        "text": "Shares jumped as the company reported higher quarterly profits and announced an expanded buyback program.",
    },
    {
        "label": "Sci/Tech",
        "text": "Researchers unveiled a new battery design that charges faster and could extend electric vehicle range significantly.",
    },
]

app = Flask(__name__)


def load_pickle(path):
    with open(path, "rb") as file_handle:
        return pickle.load(file_handle)


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as file_handle:
            return json.load(file_handle)

    return {
        "dataset": "AG News Classification Dataset (Kaggle)",
        "deployed_model": "Not trained",
        "accuracy": 0.0,
        "f1": 0.0,
        "all_models": {},
        "model_artifacts": {},
        "train_samples": 0,
        "test_samples": 0,
        "classes": DEFAULT_LABEL_MAP,
    }


def load_available_models(metrics):
    model_artifacts = metrics.get("model_artifacts", {})
    loaded_models = {}

    for model_name, artifact_name in model_artifacts.items():
        artifact_path = os.path.join(BASE_DIR, "model", artifact_name)
        if os.path.exists(artifact_path):
            try:
                loaded_models[model_name] = load_pickle(artifact_path)
            except Exception:
                continue

    if not loaded_models and os.path.exists(MODEL_PATH):
        fallback_name = metrics.get("deployed_model", "Deployed Model")
        try:
            loaded_models[fallback_name] = load_pickle(MODEL_PATH)
        except Exception:
            pass

    return loaded_models


def get_label_name(metrics, predicted_label):
    label_map = metrics.get("classes", DEFAULT_LABEL_MAP)
    if predicted_label in label_map:
        return label_map[predicted_label]
    predicted_label_str = str(predicted_label)
    if predicted_label_str in label_map:
        return label_map[predicted_label_str]
    return f"Class {predicted_label}"


def estimate_confidence(model, vector):
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(vector)
            return round(float(np.max(probabilities) * 100), 2)
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            raw_scores = model.decision_function(vector)
            if raw_scores.ndim == 1:
                raw_scores = np.column_stack([-raw_scores, raw_scores])
            stabilized = raw_scores - np.max(raw_scores, axis=1, keepdims=True)
            exp_scores = np.exp(stabilized)
            pseudo_probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            return round(float(np.max(pseudo_probabilities) * 100), 2)
        except Exception:
            return None

    return None


def extract_interpreted_tokens(model, vectorizer, vector, predicted_label, top_k=12):
    if vector.nnz == 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    token_indices = vector.indices
    token_values = vector.data
    contributions = token_values.copy()

    class_index = None
    if hasattr(model, "classes_"):
        matched = np.where(model.classes_ == predicted_label)[0]
        if matched.size > 0:
            class_index = int(matched[0])

    if class_index is not None and hasattr(model, "coef_"):
        contributions = token_values * model.coef_[class_index, token_indices]
    elif class_index is not None and hasattr(model, "feature_log_prob_"):
        contributions = token_values * model.feature_log_prob_[class_index, token_indices]

    ranked_positions = np.argsort(contributions)[::-1][:top_k]
    interpreted = []
    for position in ranked_positions:
        interpreted.append(
            {
                "token": feature_names[token_indices[position]],
                "weight": round(float(contributions[position]), 4),
            }
        )
    return interpreted


if os.path.exists(VECTORIZER_PATH):
    vectorizer = load_pickle(VECTORIZER_PATH)
else:
    vectorizer = None


@app.route("/")
def home():
    metrics = load_metrics()
    available_models = load_available_models(metrics)
    return render_template(
        "index.html",
        metrics=metrics,
        model_ready=vectorizer is not None and bool(available_models),
        sample_news=SAMPLE_NEWS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    metrics = load_metrics()
    available_models = load_available_models(metrics)

    if vectorizer is None or not available_models:
        return render_template(
            "index.html",
            metrics=metrics,
            model_ready=False,
            error_text="Model artifacts are missing. Run train.py first.",
            sample_news=SAMPLE_NEWS,
        )

    article_text = request.form.get("article_text", "").strip()
    if not article_text:
        return render_template(
            "index.html",
            metrics=metrics,
            model_ready=True,
            error_text="Enter article text before classification.",
            sample_news=SAMPLE_NEWS,
        )

    transformed = vectorizer.transform([article_text])

    all_predictions = []
    for model_name, estimator in available_models.items():
        try:
            raw_prediction = estimator.predict(transformed)[0]

            try:
                predicted_label = int(raw_prediction)
            except (TypeError, ValueError):
                predicted_label = raw_prediction

            interpreted_tokens = extract_interpreted_tokens(
                estimator,
                vectorizer,
                transformed,
                predicted_label,
                top_k=6,
            )

            all_predictions.append(
                {
                    "model_name": model_name,
                    "prediction_text": get_label_name(metrics, predicted_label),
                    "confidence": estimate_confidence(estimator, transformed),
                    "tokens": interpreted_tokens,
                    "is_deployed": model_name == metrics.get("deployed_model"),
                }
            )
        except Exception:
            continue

    if not all_predictions:
        return render_template(
            "index.html",
            metrics=metrics,
            model_ready=False,
            error_text="Model files are present, but they are incompatible with the current environment. Retrain with train.py.",
            sample_news=SAMPLE_NEWS,
        )

    deployed_result = next(
        (item for item in all_predictions if item["is_deployed"]),
        all_predictions[0],
    )

    return render_template(
        "index.html",
        metrics=metrics,
        model_ready=True,
        prediction_text=deployed_result["prediction_text"],
        confidence=deployed_result["confidence"],
        interpreted_tokens=deployed_result["tokens"],
        all_predictions=all_predictions,
        submitted_text=article_text,
        sample_news=SAMPLE_NEWS,
    )


if __name__ == "__main__":
    app.run(debug=True)