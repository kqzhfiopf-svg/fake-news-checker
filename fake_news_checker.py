import requests
from bs4 import BeautifulSoup
import re
from transformers import pipeline

# Load pretrained model (only runs once at startup)
print("[INFO] Loading pretrained fake news detection model...")
classifier = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-fake-news", tokenizer="mrm8488/bert-tiny-finetuned-fake-news")


def clean_text(text):
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.strip()


def scrape_article(url):
    """Scrape main text from a news article URL"""
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[ERROR] Failed to fetch article: {e}")
        return ""

    soup = BeautifulSoup(resp.text, 'html.parser')
    paragraphs = soup.find_all('p')
    text = " ".join(p.get_text() for p in paragraphs)
    return clean_text(text)


def predict_fake_news(text):
    if not text:
        print("[ERROR] No text to classify.")
        return
    result = classifier(text[:512])  # BERT-tiny handles up to 512 tokens
    label = result[0]['label']
    score = result[0]['score']
    print(f"[PREDICTION] {label} ({score:.2%} confidence)")


if __name__ == "__main__":
    url = input("Enter news article URL: ").strip()
    article_text = scrape_article(url)
    print("\n[SCRAPED ARTICLE PREVIEW]")
    print(article_text[:300] + "...\n")
    predict_fake_news(article_text)
