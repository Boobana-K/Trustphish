import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import shap

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from captum.attr import LayerIntegratedGradients

from feature_extractor import extract_features


# ---------------- CONFIGURATION ----------------

MODEL_DIR = "models"
BERT_DIR = os.path.join(MODEL_DIR, "distilbert")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 192
PHISHING_CLASS = 1


# ---------------- TRUSTPHISH EXPLAINER ----------------

class TrustPhishExplainer:

    def __init__(self):

        print("Loading TrustPhish explanation models...")

        if not os.path.exists(BERT_DIR):
            raise FileNotFoundError(
                "DistilBERT model not found. Train the model first."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            BERT_DIR
        )

        self.bert_model = (
            AutoModelForSequenceClassification
            .from_pretrained(BERT_DIR)
            .to(DEVICE)
        )

        self.bert_model.eval()

        # Load XGBoost
        xgb_path = os.path.join(
            MODEL_DIR, "xgboost_model.pkl"
        )

        self.xgb_model = joblib.load(xgb_path)

        # Load feature columns
        feature_path = os.path.join(
            MODEL_DIR, "feature_columns.json"
        )

        with open(feature_path, "r") as file:
            self.feature_columns = json.load(file)

        # Load ensemble configuration
        config_path = os.path.join(
            MODEL_DIR, "ensemble_config.json"
        )

        with open(config_path, "r") as file:
            self.config = json.load(file)

        # SHAP explainer
        self.shap_explainer = shap.TreeExplainer(
            self.xgb_model
        )

        print("TrustPhish explanation models loaded!")

    # ---------------- CAPTUM ----------------

    def explain_with_captum(
        self,
        subject,
        body,
        top_k=10
    ):

        text = (
            "Subject: " + str(subject)
            + " Body: " + str(body)
        )

        encoded = self.tokenizer(
            text,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        baseline_ids = torch.full_like(
            input_ids,
            self.tokenizer.pad_token_id
        )

        # Explain the phishing-class logit
        def forward_func(ids, mask):

            outputs = self.bert_model(
                input_ids=ids,
                attention_mask=mask
            )

            return outputs.logits[:, PHISHING_CLASS]

        lig = LayerIntegratedGradients(
            forward_func,
            self.bert_model.distilbert.embeddings
        )

        attributions, convergence_delta = lig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=(attention_mask,),
            n_steps=32,
            return_convergence_delta=True
        )

        # Convert embedding attribution into token scores
        token_scores = (
            attributions.sum(dim=-1)
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )

        tokens = self.tokenizer.convert_ids_to_tokens(
            input_ids[0].detach().cpu().tolist()
        )

        mask_values = (
            attention_mask[0]
            .detach()
            .cpu()
            .tolist()
        )

        # Combine WordPiece tokens into complete words
        grouped_tokens = []
        current_tokens = []
        current_scores = []

        def save_current_group():

            if not current_tokens:
                return

            word = self.tokenizer.convert_tokens_to_string(
                current_tokens
            ).strip()

            score = float(sum(current_scores))

            if word:
                grouped_tokens.append({
                    "word": word,
                    "score": score
                })

        for token, score, mask_value in zip(
            tokens,
            token_scores,
            mask_values
        ):

            if mask_value == 0:
                continue

            if token in self.tokenizer.all_special_tokens:
                save_current_group()
                current_tokens = []
                current_scores = []
                continue

            # Join subword pieces such as ##ing
            if token.startswith("##") and current_tokens:

                current_tokens.append(token)
                current_scores.append(float(score))

            else:

                save_current_group()

                current_tokens = [token]
                current_scores = [float(score)]

        save_current_group()

        # Sort by absolute influence
        grouped_tokens.sort(
            key=lambda item: abs(item["score"]),
            reverse=True
        )

        return grouped_tokens[:top_k]

    # ---------------- SHAP ----------------

    def explain_with_shap(
        self,
        feature_row,
        top_k=10
    ):

        X = pd.DataFrame(
            [feature_row],
            columns=self.feature_columns
        )

        shap_output = self.shap_explainer.shap_values(X)

        # Support different SHAP output formats
        if hasattr(shap_output, "values"):
            shap_output = shap_output.values

        if isinstance(shap_output, list):

            if len(shap_output) > PHISHING_CLASS:
                values = np.asarray(
                    shap_output[PHISHING_CLASS]
                )
            else:
                raise ValueError(
                    "SHAP phishing-class output is unavailable."
                )

        else:

            values = np.asarray(shap_output)

            if values.ndim == 3:

                # Shape: samples, features, classes
                values = values[
                    0, :, PHISHING_CLASS
                ]

            elif values.ndim == 2:

                # Shape: samples, features
                values = values[0]

            elif values.ndim == 1:

                # Shape: features
                pass

            else:
                raise ValueError(
                    "Unexpected SHAP output shape: "
                    + str(values.shape)
                )

        if len(values) != len(self.feature_columns):
            raise ValueError(
                "SHAP values do not match feature columns."
            )

        results = []

        for feature, value in zip(
            self.feature_columns,
            values
        ):

            results.append({
                "feature": feature,
                "score": float(value)
            })

        results.sort(
            key=lambda item: abs(item["score"]),
            reverse=True
        )

        return results[:top_k]

    # ---------------- COMPLETE EXPLANATION ----------------

    def explain_email(
        self,
        subject,
        body,
        url_flag=0,
        top_k=10
    ):

        print("Generating Captum explanation...")

        captum_results = self.explain_with_captum(
            subject,
            body,
            top_k
        )

        print("Generating SHAP explanation...")

        feature_row = extract_features(
            subject,
            body,
            url_flag
        )

        shap_results = self.explain_with_shap(
            feature_row,
            top_k
        )

        return {
            "captum_explanation": captum_results,
            "shap_explanation": shap_results
        }


# ---------------- TEST PROGRAM ----------------

if __name__ == "__main__":

    explainer = TrustPhishExplainer()

    sample_subject = "Urgent: Verify Your Account"

    sample_body = (
        "Your account will be suspended. "
        "Please verify your password immediately."
    )

    explanation = explainer.explain_email(
        sample_subject,
        sample_body,
        url_flag=1
    )

    print("\nCAPTUM WORD EXPLANATIONS")

    for item in explanation["captum_explanation"]:
        direction = (
            "Supports phishing"
            if item["score"] > 0
            else "Against phishing"
        )

        print(
            item["word"],
            round(item["score"], 4),
            direction
        )

    print("\nSHAP FEATURE EXPLANATIONS")

    for item in explanation["shap_explanation"]:
        direction = (
            "Supports phishing"
            if item["score"] > 0
            else "Against phishing"
        )

        print(
            item["feature"],
            round(item["score"], 4),
            direction
        )

    print("\nTrustPhish XAI explanation completed!")