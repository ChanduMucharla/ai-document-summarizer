import streamlit as st
from PyPDF2 import PdfReader
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import string

# --------------------------
# Page setup
# --------------------------
st.set_page_config(page_title="Doc Summarizer & Q&A (Local, Free)", page_icon="📄", layout="wide")

# Minimal CSS for a nicer look
st.markdown("""
<style>
.header {display:flex;gap:8px;align-items:center;margin-bottom:8px}
.header .title {font-size:1.4rem;font-weight:700}
.card {background:#0b1117; color:#e6edf3; border:1px solid #263042; padding:14px;border-radius:12px}
.chat {border:1px solid #263042; border-radius:12px; padding:12px; background:#0b1117}
.chat .bubble{margin-bottom:10px}
.chat .you{background:#111827;padding:10px;border-radius:10px}
.chat .bot{background:#0f172a;padding:10px;border-radius:10px}
.footer {opacity:.7; font-size:0.9rem}
button[kind="secondary"] {border:1px solid #334155}
</style>
""", unsafe_allow_html=True)

# --------------------------
# Helpers (no external APIs)
# --------------------------
PUNCT_TABLE = str.maketrans("", "", string.punctuation)
STOPWORDS = {
    "the","a","an","and","or","if","in","on","for","to","of","is","are","was","were","be","been","being",
    "at","by","from","as","that","this","these","those","with","it","its","into","their","there","then",
    "than","but","so","we","you","they","he","she","his","her","him","your","our","us","i","me","my",
    "about","over","under","up","down","out","not","no","yes","can","could","would","should","may","might",
    "will","shall","do","does","did","doing","done","have","has","had","having"
}

def split_sentences(text: str):
    text = re.sub(r'\s+', ' ', text).strip()
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z(0-9])', text)
    if len(parts) == 1:
        parts = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in parts if s.strip()]

def tokenize(text: str):
    text = text.lower().translate(PUNCT_TABLE)
    tokens = re.findall(r'\b[a-z0-9]+\b', text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    parts = []
    for p in reader.pages:
        try:
            t = p.extract_text() or ""
        except Exception:
            t = ""
        parts.append(t)
    return re.sub(r'\s+', ' ', " ".join(parts)).strip()

def keyword_summary(text: str, top_k: int = 8):
    toks = tokenize(text)
    if not toks:
        return []
    freq = Counter(toks)
    return [w for w, _ in freq.most_common(top_k)]

def summarize_extractive(text: str, max_sentences: int = 5):
    sents = split_sentences(text)
    if not sents:
        return "⚠️ No text to summarize."
    if len(sents) <= max_sentences:
        return " ".join(sents)

    toks_all = tokenize(text)
    if not toks_all:
        return " ".join(sents[:max_sentences])
    freq = Counter(toks_all)
    scores = []
    for idx, s in enumerate(sents):
        toks = tokenize(s)
        if not toks:
            scores.append((idx, 0.0))
            continue
        score = sum(freq[t] for t in toks) / (len(toks) + 1e-9)
        scores.append((idx, score))

    top_idx = sorted(sorted(scores, key=lambda x: x[1], reverse=True)[:max_sentences], key=lambda x: x[0])
    chosen = [sents[i] for i, _ in top_idx]
    return " ".join(chosen)

def qa_semantic(document_text: str, question: str, top_k: int = 3):
    sents = split_sentences(document_text)
    if not sents:
        return "⚠️ No document content available."
    corpus = sents + [question]
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=12000)
        X = vectorizer.fit_transform(corpus)
        sims = cosine_similarity(X[-1], X[:-1]).flatten()
    except ValueError:
        return "⚠️ Not enough content for Q&A."
    max_k = min(top_k, len(sents))
    idxs = sims.argsort()[::-1][:max_k]
    best = [sents[i] for i in idxs if sims[i] > 0.02]
    if not best:
        best = [sents[idxs[0]]]
    return " ".join(best)

def handle_meta(question: str, file_name: str, pages: int, chars: int):
    q = question.strip().lower()
    if any(kw in q for kw in ["name of the pdf", "pdf name", "file name", "filename", "document name"]):
        return f"File name: **{file_name or 'Pasted text (no file)'}**"
    if any(kw in q for kw in ["how many pages", "page count", "number of pages"]):
        if file_name:
            return f"Pages: **{pages}**"
        return "This is pasted text, so there’s no page count."
    if any(kw in q for kw in ["how many characters", "char count", "characters in document"]):
        return f"Characters: **{chars}**"
    return None

# --------------------------
# Session state
# --------------------------
if "document_text" not in st.session_state:
    st.session_state.document_text = ""
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "chat" not in st.session_state:
    st.session_state.chat = []
if "file_name" not in st.session_state:
    st.session_state.file_name = ""
if "meta_pages" not in st.session_state:
    st.session_state.meta_pages = 0
if "meta_chars" not in st.session_state:
    st.session_state.meta_chars = 0

# --------------------------
# UI
# --------------------------
st.markdown('<div class="header"><span class="title">📄 Local Document Summarizer & Q&A (No API)</span></div>', unsafe_allow_html=True)
left, right = st.columns([1, 1])

with left:
    st.subheader("📤 Upload or Paste")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    pasted = st.text_area("Or paste text", height=160, placeholder="Paste your document text here")

    if uploaded is not None:
        with st.spinner("Extracting text from PDF..."):
            text = extract_text_from_pdf(uploaded)
            st.session_state.document_text = text
            st.session_state.file_name = uploaded.name
            try:
                st.session_state.meta_pages = len(PdfReader(uploaded).pages)
            except Exception:
                st.session_state.meta_pages = 0
            st.session_state.meta_chars = len(text)
        st.success(f"Loaded **{uploaded.name}** • {st.session_state.meta_pages} pages • {st.session_state.meta_chars} characters")
    elif pasted.strip():
        text = re.sub(r'\s+', ' ', pasted.strip())
        st.session_state.document_text = text
        st.session_state.file_name = ""
        st.session_state.meta_pages = 0
        st.session_state.meta_chars = len(text)

    with st.expander("⚙️ Summary settings"):
        max_sents = st.slider("Number of sentences", 2, 12, 5)
        show_keywords = st.checkbox("Show top keywords", value=True)

    if st.button("🧠 Summarize Document", use_container_width=True):
        if not st.session_state.document_text:
            st.warning("Please upload a PDF or paste some text first.")
        else:
            st.session_state.summary = summarize_extractive(st.session_state.document_text, max_sentences=max_sents)
            st.success("Summary generated!")

    if st.session_state.summary:
        st.subheader("📌 Summary")
        st.markdown(f'<div class="card">{st.session_state.summary}</div>', unsafe_allow_html=True)
        if show_keywords:
            keys = keyword_summary(st.session_state.document_text, 8)
            if keys:
                st.caption("Top keywords: " + ", ".join(keys))
        st.download_button(
            "⬇️ Download summary (.txt)",
            data=st.session_state.summary,
            file_name="summary.txt",
            mime="text/plain",
            use_container_width=True
        )

with right:
    st.subheader("💬 Ask Questions")
    colc1, colc2 = st.columns([1,1])
    if colc1.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.chat = []
    if colc2.button("ℹ️ Doc Stats", use_container_width=True):
        st.info(
            f"**File:** {st.session_state.file_name or 'Pasted text'}  \n"
            f"**Pages:** {st.session_state.meta_pages}  \n"
            f"**Characters:** {st.session_state.meta_chars}"
        )

    st.markdown('<div class="chat">', unsafe_allow_html=True)
    for turn in st.session_state.chat:
        bubble_class = "you" if turn["role"] == "user" else "bot"
        st.markdown(f'<div class="bubble {bubble_class}"><strong>{"You" if bubble_class=="you" else "Bot"}:</strong> {turn["content"]}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    q = st.text_input("Type your question:", placeholder="Enter your question here")
    if st.button("➡️ Ask", use_container_width=True):
        if not (st.session_state.document_text or st.session_state.summary):
            st.warning("Please upload or paste a document first.")
        elif not q.strip():
            st.warning("Please type a question.")
        else:
            st.session_state.chat.append({"role": "user", "content": q.strip()})
            meta_ans = handle_meta(q, st.session_state.file_name, st.session_state.meta_pages, st.session_state.meta_chars)
            if meta_ans:
                st.session_state.chat.append({"role": "bot", "content": meta_ans})
            else:
                lower_q = q.strip().lower()
                if lower_q in {"what is this about", "what's this about", "what is the document about", "what is this", "topic", "topic?"}:
                    if st.session_state.summary:
                        ans = st.session_state.summary
                    else:
                        keys = keyword_summary(st.session_state.document_text, 6)
                        first = split_sentences(st.session_state.document_text)[:2]
                        ans = ""
                        if keys:
                            ans += f"This document is mainly about: **{', '.join(keys)}**. "
                        if first:
                            ans += " ".join(first)
                        if not ans:
                            ans = "I couldn't infer the topic from the text."
                    st.session_state.chat.append({"role": "bot", "content": ans})
                else:
                    context_src = st.session_state.summary if st.session_state.summary else st.session_state.document_text
                    ans = qa_semantic(context_src, q.strip(), top_k=3)
                    st.session_state.chat.append({"role": "bot", "content": ans})
            st.rerun()

st.markdown('<div class="footer">Made with ❤️ — fully local (no API keys). For best results, upload text-based PDFs.</div>', unsafe_allow_html=True)

