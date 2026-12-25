[text](../../../Downloads/CEAS_08.csv)# TrustPhish

### Explainable Phishing Email Detection Using DistilBERT, XGBoost, Captum and SHAP

TrustPhish is an AI-based phishing email detection system that analyses email content and metadata to identify potentially suspicious emails.

The system combines two machine learning approaches:

- **DistilBERT:** Analyses email text.
- **XGBoost:** Analyses structured email features.
- **Ensemble Model:** Combines predictions from both models.
- **Captum:** Explains word-level model contributions.
- **SHAP:** Explains feature-level model contributions.

The project provides a Streamlit web application where users can enter an email subject and message to receive a prediction and explanations.
## Project Structure

```text
TrustPhish/
│
├── dataset/
│   └── CEAS_08.csv
│
├── models/
│   ├── distilbert/
│   ├── xgboost_model.pkl
│   ├── feature_columns.json
│   └── ensemble_config.json
│
├── feature_extractor.py
├── train_model.py
├── xai_explainer.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone or download the project.
2. Install the required Python libraries:

```bash
pip install -r requirements.txt
```

3. Make sure the dataset is placed inside the `dataset` folder.
4. Train the models:

```bash
python train_model.py
```

5. Start the web application:

```bash
python -m streamlit run app.py
```

6. Open the local URL displayed in the terminal.
## Model Performance

The models were evaluated using a separate test dataset containing 5,874 emails.

| Metric | DistilBERT | XGBoost | Ensemble |
|---|---:|---:|---:|
| Accuracy | 99.69% | 98.37% | 99.71% |
| Precision | 99.63% | 98.24% | 99.70% |
| Recall | 99.82% | 98.84% | 99.79% |
| F1-Score | 99.73% | 98.54% | 99.74% |
| ROC-AUC | 99.99% | 99.78% | 99.97% |

These results represent performance on the selected test dataset. Real-world performance may differ.

## Limitations

- Predictions are not guaranteed to be correct.
- Dataset patterns may differ from real-world phishing emails.
- The system does not open links or attachments.
- The URL indicator is used as a feature; URLs are not visited.
- Captum and SHAP explanations show model influence, not proof of malicious activity.
-## How to Use

1. Run the Streamlit application.
2. Enter the email subject.
3. Paste the email content.
4. Click the Analyse Email button.
5. View the prediction and model score.
6. Review Captum word explanations and SHAP feature explanations.

## Safety and Privacy

- Do not enter passwords, OTPs or sensitive personal information.
- Do not click suspicious links from tested emails.
- The application does not automatically open URLs or attachments.
- Predictions should be treated as AI-assisted assessments, not definitive security decisions.

## Disclaimer

TrustPhish is an academic project developed for educational and research purposes. It is not a replacement for professional email security systems.