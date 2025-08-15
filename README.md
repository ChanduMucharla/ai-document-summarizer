
# 📄 AI Document Summarizer & Q&A (Free, Polished UI)

A modern Streamlit app to upload or paste documents, summarize them, and ask questions — powered by **free Hugging Face models**.

## ✨ Features
- Two-column responsive layout
- Chat-style Q&A with clear history
- Custom theme & CSS for a professional look
- Paste text or upload PDF (PyPDF2)
- Configurable models and context limits
- Zero-cost to run (Hugging Face Inference API)

## 🚀 Quickstart
```bash
pip install -r requirements.txt
echo "HF_API_KEY=hf_your_token_here" > .env
streamlit run app.py
```

## 🔧 Environment
Create a `.env` file:
```
HF_API_KEY=hf_your_token_here
```

## 🧠 Models
- Summarization: `facebook/bart-large-cnn`
- Q&A: `deepset/roberta-base-squad2`

You can change these in the sidebar.

## 📦 Deploy to Streamlit Cloud
1. Push to GitHub
2. In Streamlit Cloud, set **Secrets** with `HF_API_KEY`
3. Deploy — you're live!
