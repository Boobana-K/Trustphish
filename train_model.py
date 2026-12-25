import os
import json
import random
import joblib
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from xgboost import XGBClassifier

from feature_extractor import extract_features_from_dataframe


# ---------------- CONFIGURATION ----------------

DATA_PATH = "dataset/CEAS_08.csv"
MODEL_DIR = "models"
BERT_DIR = os.path.join(MODEL_DIR, "distilbert")

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 192
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 2e-5
RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- DATASET ----------------

class EmailDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoded = self.tokenizer(
            self.texts[index],
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        }


# ---------------- TEXT PREPARATION ----------------

def prepare_text(df):

    subject = df["subject"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)

    return (
        "Subject: " + subject + " Body: " + body
    ).tolist()


# ---------------- BERT TRAINING ----------------

def train_bert(model, train_loader, val_loader):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        print(f"\nDistilBERT Epoch {epoch + 1}/{EPOCHS}")

        for batch_number, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_loss += loss.item()

            if (batch_number + 1) % 100 == 0:
                print(
                    f"Training batches: {batch_number + 1}"
                )

        print(
            "Average training loss:",
            total_loss / max(len(train_loader), 1)
        )

        val_probs = predict_bert(model, val_loader)
        val_preds = (val_probs >= 0.5).astype(int)

        score = f1_score(
            val_loader.dataset.labels,
            val_preds,
            zero_division=0
        )

        print("Validation F1:", round(score, 4))

        if score > best_f1:
            best_f1 = score

            model.save_pretrained(BERT_DIR)

            print("Best DistilBERT model saved.")

    return model


def predict_bert(model, loader):

    model.eval()
    probabilities = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probs = torch.softmax(
                outputs.logits, dim=1
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy()
            )

    return np.array(probabilities)


# ---------------- EVALUATION ----------------

def evaluate_model(name, labels, predictions, probabilities):

    print(f"\n{name} RESULTS")

    print("Accuracy:", round(
        accuracy_score(labels, predictions), 4
    ))

    print("Precision:", round(
        precision_score(labels, predictions, zero_division=0), 4
    ))

    print("Recall:", round(
        recall_score(labels, predictions, zero_division=0), 4
    ))

    print("F1 Score:", round(
        f1_score(labels, predictions, zero_division=0), 4
    ))

    try:
        print("ROC-AUC:", round(
            roc_auc_score(labels, probabilities), 4
        ))
    except ValueError:
        print("ROC-AUC unavailable")

    print("\nConfusion Matrix:")
    print(confusion_matrix(labels, predictions))

    print("\nClassification Report:")
    print(classification_report(
        labels,
        predictions,
        zero_division=0
    ))


# ---------------- MAIN PROGRAM ----------------

def main():

    set_seed(RANDOM_SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("TrustPhish Training Started")
    print("Device:", DEVICE)

    # Load dataset
    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    required = ["subject", "body", "label", "urls"]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    df = df.dropna(subset=["label"]).copy()

    df["label"] = pd.to_numeric(
        df["label"], errors="coerce"
    )

    df = df.dropna(subset=["label"]).copy()

    df = df[df["label"].isin([0, 1])].copy()

    df["label"] = df["label"].astype(int)

    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")

    print("Dataset shape:", df.shape)
    print("Label distribution:")
    print(df["label"].value_counts())

    # Split data before feature processing
    indices = np.arange(len(df))
    labels = df["label"].values

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.1765,
        random_state=RANDOM_SEED,
        stratify=labels[train_val_idx]
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    print("\nTrain:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    # Extract structured features
    print("\nExtracting structured features...")

    X_train = extract_features_from_dataframe(train_df)
    X_val = extract_features_from_dataframe(val_df)
    X_test = extract_features_from_dataframe(test_df)

    feature_columns = X_train.columns.tolist()

    X_val = X_val[feature_columns]
    X_test = X_test[feature_columns]

    with open(
        os.path.join(MODEL_DIR, "feature_columns.json"),
        "w"
    ) as file:
        json.dump(feature_columns, file, indent=4)

    # Train XGBoost
    print("\nTraining XGBoost...")

    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    xgb_model.fit(X_train, y_train)

    joblib.dump(
        xgb_model,
        os.path.join(MODEL_DIR, "xgboost_model.pkl")
    )

    xgb_val_probs = xgb_model.predict_proba(X_val)[:, 1]
    xgb_test_probs = xgb_model.predict_proba(X_test)[:, 1]

    # Load DistilBERT tokenizer
    print("\nLoading DistilBERT...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_texts = prepare_text(train_df)
    val_texts = prepare_text(val_df)
    test_texts = prepare_text(test_df)

    train_dataset = EmailDataset(
        train_texts, y_train, tokenizer
    )

    val_dataset = EmailDataset(
        val_texts, y_val, tokenizer
    )

    test_dataset = EmailDataset(
        test_texts, y_test, tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Train DistilBERT
    print("\nTraining DistilBERT...")

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    bert_model.to(DEVICE)

    train_bert(
        bert_model,
        train_loader,
        val_loader
    )

    # Load best saved model
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        BERT_DIR
    ).to(DEVICE)

    bert_val_probs = predict_bert(
        bert_model, val_loader
    )

    bert_test_probs = predict_bert(
        bert_model, test_loader
    )

    # Tune ensemble weight using validation only
    print("\nSelecting ensemble weight...")

    best_weight = 0.7
    best_val_f1 = -1

    for weight in [0.5, 0.6, 0.7, 0.8, 0.9]:

        combined = (
            weight * bert_val_probs
            + (1 - weight) * xgb_val_probs
        )

        predictions = (combined >= 0.5).astype(int)

        score = f1_score(
            y_val, predictions, zero_division=0
        )

        print(
            f"BERT weight {weight}: Validation F1 = {score:.4f}"
        )

        if score > best_val_f1:
            best_val_f1 = score
            best_weight = weight

    # Final test evaluation
    bert_test_preds = (bert_test_probs >= 0.5).astype(int)
    xgb_test_preds = (xgb_test_probs >= 0.5).astype(int)

    ensemble_test_probs = (
        best_weight * bert_test_probs
        + (1 - best_weight) * xgb_test_probs
    )

    ensemble_test_preds = (
        ensemble_test_probs >= 0.5
    ).astype(int)

    evaluate_model(
        "DistilBERT",
        y_test,
        bert_test_preds,
        bert_test_probs
    )

    evaluate_model(
        "XGBoost",
        y_test,
        xgb_test_preds,
        xgb_test_probs
    )

    evaluate_model(
        "Ensemble",
        y_test,
        ensemble_test_preds,
        ensemble_test_probs
    )

    # Save ensemble configuration
    config = {
        "bert_weight": float(best_weight),
        "xgboost_weight": float(1 - best_weight),
        "threshold": 0.5,
        "label_mapping": {
            "0": "Legitimate",
            "1": "Phishing"
        }
    }

    with open(
        os.path.join(MODEL_DIR, "ensemble_config.json"),
        "w"
    ) as file:
        json.dump(config, file, indent=4)

    tokenizer.save_pretrained(BERT_DIR)

    print("\nTrustPhish training completed!")
    print("Models saved inside:", MODEL_DIR)


if __name__ == "__main__":
    main()