# AG News Text Classification Dashboard

## Overview
This project classifies news text into four categories:

1. World
2. Sports
3. Business
4. Sci/Tech

It trains and compares three models:

1. Naive Bayes
2. Linear SVM
3. Logistic Regression

The best model (by weighted F1, then accuracy) is deployed to the Flask dashboard.

## Dataset
Primary source: AG News Classification Dataset on Kaggle

https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset

The training script tries to download the dataset directly from Kaggle into the data folder.

## Features
1. Automatic Kaggle dataset download in train.py (when Kaggle API is configured)
2. Model comparison table with Accuracy and weighted F1
3. Confusion matrix for deployed model
4. Category word cloud visualization
5. Interactive dashboard for live predictions
6. Token-level interpretation view showing what vocabulary influenced the prediction

## Setup
1. Create and activate a virtual environment.
2. Install dependencies.

```bash
pip install -r requirements.txt
```

## Kaggle API Setup (required for automatic download)
1. Create a Kaggle account.
2. Go to Kaggle Account settings and generate an API token.
3. Place kaggle.json in:
	1. Windows: C:/Users/<your-user>/.kaggle/kaggle.json
4. Restrict file permissions if needed.

If Kaggle API is not configured, download train.csv and test.csv manually from Kaggle and place them anywhere under data.

## Train
```bash
python train.py
```

Generated artifacts:

1. model/news_model.pkl
2. model/vectorizer.pkl
3. model/metrics.json
4. static/confusion_matrix.png
5. static/category_wordclouds.png

## Run App
```bash
python app.py
```

Open http://127.0.0.1:5000