# ⚖️ Wakeel AI — Pakistan Legal QnA Bot

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.x-black?style=for-the-badge&logo=flask)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Embeddings-F7931E?style=for-the-badge&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Pakistan's Legal Aid QnA Bot powered by FAISS Semantic Search**

*Free legal information for Pakistani citizens — no lawyer needed to understand your rights*

</div>

---

## 📌 About The Project

**Wakeel AI** is a semantic search-based Legal QnA Bot built for Pakistani citizens who cannot afford a lawyer. The user describes their legal problem in plain English or Roman Urdu, and the bot instantly finds the most relevant legal answers from a curated dataset of Pakistani laws.

This project was built as part of **Lab 10 — Programming for AI** course, following the exact same pipeline as the **HadithBot** demonstrated in class:

> Dataset → Preprocess → Embed → FAISS Index → Similarity Search → Flask UI

---

## 🎯 Features

- 🔍 **Semantic Search** — FAISS-powered similarity matching, not just keyword search
- ⚖️ **36 Legal QnA Pairs** across 12 categories of Pakistani law
- 🏛️ **Real Law References** — PPC, CrPC, PECA 2016, Muslim Family Laws Ordinance, and more
- 💬 **English & Roman Urdu** queries both supported
- ⚡ **Instant Results** — sub-second FAISS vector search
- 📊 **Similarity Score** — each result shows how closely it matched your query
- 🎨 **Professional UI** — black & gold themed Flask web interface

---

## 🗂️ Legal Categories Covered

| Category | Laws Referenced |
|----------|----------------|
| 🏠 Tenant Rights | Rent Restriction Ordinance |
| 💼 Labour Law | Industrial Relations Act 2012 |
| 👨‍👩‍👧 Family Law | Muslim Family Laws Ordinance 1961 |
| 💻 Cyber Law | PECA 2016 |
| 🚔 Criminal Law | CrPC 1898 |
| 🏛️ Inheritance Law | Succession Act 1925 |
| 📜 Property Law | Civil Procedure Code 1908 |
| 📋 Contract Law | Contract Act 1872 |
| 🛡️ Consumer Rights | Consumer Protection Acts |
| ⚖️ Constitutional Rights | Constitution of Pakistan 1973 |
| 👩 Workplace Harassment | Harassment of Women at Workplace Act 2010 |
| 💰 Tax Law | Income Tax Ordinance 2001 |

---

## 🔧 Pipeline Architecture

```
legal_qna_dataset.csv
        │
        ▼
  [ Preprocessing ]
  clean_text() — lowercase, remove symbols, normalize
        │
        ▼
  [ Embedding ]
  TF-IDF Vectorizer (1024-dim)
  → MiniLM-ready (swap in SentenceTransformer for Colab)
        │
        ▼
  [ FAISS Index ]
  IndexFlatL2 — Euclidean Distance
        │
        ▼
  [ Similarity Search ]
  query → embed → faiss.search() → top-k results
        │
        ▼
  [ Flask + HTML UI ]
  Results displayed with similarity score & law reference
```

---

## 📁 Project Structure

```
wakeel_ai/
├── app.py                    # Flask server & API routes
├── pipeline.py               # Core pipeline: embed, index, search
├── legal_qna_dataset.csv     # 36 legal QnA pairs dataset
├── templates/
│   └── index.html            # Frontend UI (black & gold theme)
├── wakeel_faiss.index        # Generated FAISS index (auto-created)
├── wakeel_embeddings.npy     # Generated embeddings (auto-created)
├── wakeel_vectorizer.pkl     # Generated vectorizer (auto-created)
└── WakeelAI_QnABot.ipynb     # Notebook documentation
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/nalain-110/wakeel-ai.git
cd wakeel-ai
```

**2. Install dependencies**
```bash
pip install flask faiss-cpu scikit-learn pandas numpy
```

**3. Build the FAISS index**
```bash
python pipeline.py
```

You will see:
```
[1] Dataset loaded: 36 QnA pairs
[2] Preprocessing done.
[3] Building embeddings...  shape: (36, 1024)
[4] FAISS index built — 36 vectors indexed
[5] Artifacts saved.
PIPELINE COMPLETE
```

**4. Start the Flask server**
```bash
python app.py
```

**5. Open in browser**
```
http://127.0.0.1:5000
```

---

## 🖥️ Usage

Type your legal problem naturally:

| You Type | Bot Finds |
|----------|-----------|
| `"mera landlord mujhe nikal raha hai"` | Tenant Rights — Rent Restriction Ordinance |
| `"I was fired without notice"` | Labour Law — Industrial Relations Act 2012 |
| `"online harassment ho raha hai"` | Cyber Law — PECA 2016 |
| `"divorce rights for women"` | Family Law — Muslim Family Laws Ordinance 1961 |
| `"how to file FIR"` | Criminal Law — CrPC 1898 |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Main UI |
| `POST` | `/api/search` | Search legal QnA |
| `GET` | `/api/stats` | Index statistics |
| `GET` | `/api/categories` | All law categories |

**Search Request:**
```json
POST /api/search
{
  "query": "my landlord wants to evict me",
  "top_k": 3
}
```

**Search Response:**
```json
{
  "success": true,
  "results": [
    {
      "rank": 1,
      "question": "What are my rights as a tenant if my landlord wants to evict me?",
      "answer": "A tenant cannot be evicted without a court order in Pakistan...",
      "category": "Tenant Rights",
      "law_reference": "Rent Restriction Ordinance",
      "distance": 1.2938
    }
  ]
}
```

---

## 🆚 Comparison with HadithBot (Class Pipeline)

| Step | HadithBot | Wakeel AI |
|------|-----------|-----------|
| Dataset | Hadith CSV | Legal QnA CSV |
| `clean_text()` | ✅ | ✅ Same function |
| Embedding | MiniLM 384-dim | TF-IDF 1024-dim |
| FAISS Index | `IndexFlatL2` | `IndexFlatL2` Same |
| Search | `get_similar_hadith()` | `get_similar_legal_qna()` |
| Output | Terminal | Flask + HTML UI |

---

## ⚠️ Disclaimer

> This bot provides **general legal information only** — not formal legal advice. Always consult a licensed Pakistani lawyer for your specific case. Laws may change; verify with official sources.

---

## 👨‍💻 Author

**Syed Nalain Abbas**
- 🎓 BSAI — 4th Semester
- 💼 ML Intern @ CodeAlpha
- 🐙 GitHub: [@nalain-110](https://github.com/nalain-110)
- 💼 LinkedIn: [Syed Nalain Abbas](https://linkedin.com/in/nalain-110)

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">
Made with ❤️ for Pakistani citizens who deserve to know their rights.
</div>
