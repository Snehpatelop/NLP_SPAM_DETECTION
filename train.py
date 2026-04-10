import json
import pickle
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from wordcloud import WordCloud

DATASET_SLUG = "amananandrai/ag-news-classification-dataset"

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
STATIC_DIR = Path("static")

MODEL_PATH = MODEL_DIR / "news_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

LABEL_MAP = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech",
}


def model_filename(model_name):
    slug = model_name.lower().replace(" ", "_").replace("/", "_")
    return f"news_model_{slug}.pkl"


def ensure_directories():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)


def find_dataset_files():
    train_candidates = sorted(DATA_DIR.rglob("train.csv"))
    test_candidates = sorted(DATA_DIR.rglob("test.csv"))

    if train_candidates and test_candidates:
        return train_candidates[0], test_candidates[0]
    return None, None


def download_dataset_from_kaggle():
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        DATASET_SLUG,
        "-p",
        str(DATA_DIR),
        "--unzip",
    ]

    print("Downloading AG News dataset from Kaggle...")
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        if completed.stdout.strip():
            print(completed.stdout.strip())
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Kaggle CLI was not found. Install it with 'pip install kaggle' and set up kaggle.json API credentials."
        ) from exc
    except subprocess.CalledProcessError as exc:
        details = exc.stderr.strip() if exc.stderr else str(exc)
        raise RuntimeError(
            "Kaggle download failed. Make sure ~/.kaggle/kaggle.json is configured, then rerun train.py.\n"
            f"Details: {details}"
        ) from exc


def load_ag_news_split(csv_path):
    dataframe = pd.read_csv(csv_path, header=None, names=["label", "title", "description"])
    dataframe["label"] = pd.to_numeric(dataframe["label"], errors="coerce")
    dataframe = dataframe.dropna(subset=["label"]).copy()
    dataframe["label"] = dataframe["label"].astype(int)

    dataframe["title"] = dataframe["title"].fillna("").astype(str)
    dataframe["description"] = dataframe["description"].fillna("").astype(str)
    dataframe["text"] = (dataframe["title"] + " " + dataframe["description"]).str.strip()
    dataframe = dataframe[dataframe["text"] != ""].copy()
    return dataframe


def create_confusion_matrix(y_true, y_pred):
    labels = sorted(LABEL_MAP.keys())
    class_names = [LABEL_MAP[label] for label in labels]

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix (Deployed Model)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def create_category_wordclouds(train_df):
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for axis, label in zip(axes, sorted(LABEL_MAP.keys())):
        text_blob = " ".join(train_df.loc[train_df["label"] == label, "text"].tolist())
        if text_blob.strip():
            cloud = WordCloud(
                width=900,
                height=450,
                background_color="white",
                max_words=170,
                collocations=False,
            ).generate(text_blob)
            axis.imshow(cloud, interpolation="bilinear")
        axis.set_title(LABEL_MAP[label], fontsize=14)
        axis.axis("off")

    figure.suptitle("Word Clouds By News Category", fontsize=18)
    figure.tight_layout(rect=[0, 0.03, 1, 0.96])
    figure.savefig(STATIC_DIR / "category_wordclouds.png", dpi=150)
    plt.close(figure)


def main():
    ensure_directories()

    train_path, test_path = find_dataset_files()
    if train_path is None or test_path is None:
        download_dataset_from_kaggle()
        train_path, test_path = find_dataset_files()

    if train_path is None or test_path is None:
        raise RuntimeError(
            "Could not locate train.csv and test.csv in the data folder after Kaggle download."
        )

    print(f"Using training data: {train_path}")
    print(f"Using testing data: {test_path}")

    train_df = load_ag_news_split(train_path)
    test_df = load_ag_news_split(test_path)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=40000,
        min_df=2,
    )

    x_train = vectorizer.fit_transform(train_df["text"])
    x_test = vectorizer.transform(test_df["text"])
    y_train = train_df["label"]
    y_test = test_df["label"]

    models = {
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(),
        "Logistic Regression": LogisticRegression(max_iter=1500),
    }

    all_scores = {}
    trained_models = {}
    predictions = {}

    for model_name, estimator in models.items():
        print(f"Training {model_name}...")
        estimator.fit(x_train, y_train)
        y_pred = estimator.predict(x_test)

        accuracy = accuracy_score(y_test, y_pred)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted")

        all_scores[model_name] = {
            "accuracy": round(accuracy * 100, 2),
            "f1": round(weighted_f1 * 100, 2),
        }
        trained_models[model_name] = estimator
        predictions[model_name] = y_pred

        print(
            f"{model_name}: Accuracy={all_scores[model_name]['accuracy']}% | "
            f"F1={all_scores[model_name]['f1']}%"
        )

    deployed_model_name = max(
        all_scores,
        key=lambda item: (all_scores[item]["f1"], all_scores[item]["accuracy"]),
    )
    deployed_model = trained_models[deployed_model_name]
    deployed_predictions = predictions[deployed_model_name]

    model_artifacts = {}
    for model_name, estimator in trained_models.items():
        artifact_name = model_filename(model_name)
        artifact_path = MODEL_DIR / artifact_name
        with open(artifact_path, "wb") as file_handle:
            pickle.dump(estimator, file_handle)
        model_artifacts[model_name] = artifact_name

    with open(MODEL_PATH, "wb") as file_handle:
        pickle.dump(deployed_model, file_handle)
    with open(VECTORIZER_PATH, "wb") as file_handle:
        pickle.dump(vectorizer, file_handle)

    metrics = {
        "dataset": "AG News Classification Dataset (Kaggle)",
        "deployed_model": deployed_model_name,
        "accuracy": all_scores[deployed_model_name]["accuracy"],
        "f1": all_scores[deployed_model_name]["f1"],
        "all_models": all_scores,
        "model_artifacts": model_artifacts,
        "train_samples": int(train_df.shape[0]),
        "test_samples": int(test_df.shape[0]),
        "classes": {str(key): value for key, value in LABEL_MAP.items()},
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file_handle:
        json.dump(metrics, file_handle, indent=2)

    create_confusion_matrix(y_test, deployed_predictions)
    create_category_wordclouds(train_df)

    print("Training complete.")
    print(f"Deployed model: {deployed_model_name}")
    print(f"Model artifact: {MODEL_PATH}")
    print(f"Vectorizer artifact: {VECTORIZER_PATH}")
    print(f"Metrics file: {METRICS_PATH}")


if __name__ == "__main__":
    main()