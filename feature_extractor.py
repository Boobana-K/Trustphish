import re
import ipaddress
import pandas as pd
from urllib.parse import urlparse

URGENCY_WORDS = [
    "urgent", "immediately", "verify", "suspended",
    "account", "password", "confirm", "update",
    "login", "click", "limited", "expire",
    "payment", "security", "winner", "free"
]

SHORTENED_DOMAINS = [
    "bit.ly", "tinyurl.com", "t.co",
    "goo.gl", "is.gd", "ow.ly", "buff.ly"
]

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.IGNORECASE
)


def extract_urls(text):
    text = str(text)
    return URL_PATTERN.findall(text)


def is_ip_address_url(url):
    try:
        host = urlparse(
            url if "://" in url else "http://" + url
        ).hostname

        if host:
            ipaddress.ip_address(host)
            return 1

    except ValueError:
        pass

    return 0


def is_shortened_url(url):
    try:
        host = urlparse(
            url if "://" in url else "http://" + url
        ).hostname

        if host:
            return int(host.lower() in SHORTENED_DOMAINS)

    except Exception:
        pass

    return 0


def extract_features(subject, body, url_flag=0):
    subject = str(subject) if pd.notna(subject) else ""
    body = str(body) if pd.notna(body) else ""

    text = subject + " " + body
    lower_text = text.lower()

    urls = extract_urls(text)

    total_chars = len(text)

    special_chars = sum(
        not char.isalnum() and not char.isspace()
        for char in text
    )

    uppercase_chars = sum(
        char.isupper() for char in text
    )

    features = {
        "has_url": int(url_flag) if str(url_flag).strip() in ("0", "1", "0.0", "1.0") else int(bool(urls)),
        "url_count": len(urls),
        "contains_ip_url": int(any(is_ip_address_url(u) for u in urls)),
        "contains_shortened_url": int(any(is_shortened_url(u) for u in urls)),
        "urgency_score": sum(
            lower_text.count(word) for word in URGENCY_WORDS
        ),
        "special_char_ratio": special_chars / max(total_chars, 1),
        "uppercase_ratio": uppercase_chars / max(total_chars, 1),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "subject_length": len(subject),
        "body_length": len(body),
        "word_count": len(text.split())
    }

    return features


def extract_features_from_dataframe(df):
    required_columns = ["subject", "body", "urls"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    rows = []

    for _, row in df.iterrows():
        features = extract_features(
            row["subject"],
            row["body"],
            row["urls"]
        )
        rows.append(features)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("TrustPhish Feature Extractor Loaded Successfully!")