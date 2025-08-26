import requests
from bs4 import BeautifulSoup
import re
from transformers import pipeline

# Load pretrained model (only once at startup)
print("[INFO] Loading pretrained fake news detection model...")
classifier = pipeline(
    "text-classification",
    model="mrm8488/bert-tiny-finetuned-fake-news",
    tokenizer="mrm8488/bert-tiny-finetuned-fake-news",
    truncation=True,
    padding=True
)

def clean_text(text: str) -> str:
    """Clean extracted text for prediction."""
    text = re.sub(r'\[.*?\]', '', text)         # remove [brackets]
    text = re.sub(r'http\S+', '', text)         # remove URLs
    text = re.sub(r'\s+', ' ', text)            # collapse whitespace
    return text.strip()

def scrape_article(url: str) -> str:
    """Scrape main text from a news article URL"""
    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[ERROR] Failed to fetch article: {e}")
        return ""

    soup = BeautifulSoup(resp.text, 'html.parser')

    # Try common article containers
    paragraphs = soup.find_all('p')
    if not paragraphs:
        article_div = soup.find('div', {'class': re.compile(r'(article|content|story)-body', re.I)})
        if article_div:
            paragraphs = article_div.find_all('p')

    text = " ".join(p.get_text() for p in paragraphs)
    return clean_text(text)

def predict_fake_news(text: str):
    """Predict fake/real news from text"""
    if not text:
        print("[ERROR] No text to classify.")
        return

    # Split into chunks (512 tokens ~ 800–1000 chars)
    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    results = []

    for chunk in chunks:
        result = classifier(chunk)[0]
        results.append(result)

    # Aggregate results
    fake_score = sum(r['score'] for r in results if r['label'].lower().startswith("fake"))
    real_score = sum(r['score'] for r in results if not r['label'].lower().startswith("fake"))

    label = "FAKE" if fake_score > real_score else "REAL"
    confidence = max(fake_score, real_score) / (fake_score + real_score)

    print(f"[PREDICTION] {label} ({confidence:.2%} confidence)")

if __name__ == "__main__":
    url = input("Enter news article URL: ").strip()
    article_text = scrape_article(url)
    print("\n[SCRAPED ARTICLE PREVIEW]")
    print(article_text[:500] + "...\n")
    predict_fake_news(article_text)
