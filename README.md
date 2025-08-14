# 📰 Fake News Checker (No Dataset Required)

A Python script that scrapes any news article from the web and detects whether it is **FAKE** or **REAL** using a **pretrained NLP model** — no dataset or training required.

This tool uses:
- **BeautifulSoup4** to scrape text from a webpage.
- **Hugging Face Transformers** with the pretrained `mrm8488/bert-tiny-finetuned-fake-news` model.
- **BERT-tiny** for fast predictions (works offline after first model download).

---

## 🚀 Features
- ✅ **No dataset required** — uses pretrained model.
- ✅ Works with **any online news article URL**.
- ✅ **Confidence score** for predictions.
- ✅ Scrapes article text automatically.
- ✅ Easy to extend into a web app.

---

## 📦 Installation

1. **Clone this repository** or download `fake_news_checker.py`.
2. **Install dependencies**:

```bash
pip install requests beautifulsoup4 transformers torch
