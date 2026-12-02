# AI Doubt Clarification Assistant

> **Internship Task ID:** `AI-LT-006`  
> **Organization:** Data Alcott Systems (AI & Data Science Track)  
> **Student Name:** Dharshan M  
> **Student Code:** `DAS015035`

---

## 1. Project Overview

The **AI Doubt Clarification Assistant** (*Alcott AI Mentor*) is an end-to-end, full-stack NLP-powered chatbot web application built to help students resolve technical and internship-related doubts in real time. Instead of returning hardcoded frontend replies, every user message is processed by a modular Python + Flask backend powered by **NLTK** preprocessing, **Scikit-learn TF-IDF Vectorization**, **Cosine Similarity matching**, **Intent Classification**, **Sentiment Analysis**, **Multi-turn Context Tracking**, and **JSON-backed Analytics**.

---

## 2. Project Objectives

- Deliver accurate, explainable doubt resolution using classical NLP retrieval (`TF-IDF + Cosine Similarity`) over an 84-FAQ structured JSON knowledge base.
- Support natural multi-turn follow-up queries (e.g., *"Can you explain that again?"*, *"Give me an example"*, *"What are its types?"*).
- Detect user sentiment (`positive`, `neutral`, `negative`) and respond with empathetic, encouraging phrasing when learners express confusion.
- Provide multi-language interaction across **English**, **Tamil (தமிழ்)**, and **Hindi (हिन्दी)** with cross-lingual term mapping.
- Expose a clean REST API consumed by a modern, responsive **React.js + Vite** SaaS interface with Dark/Light themes, conversation history, Knowledge Base Explorer, and an **Admin Analytics Dashboard**.

---

## 3. Technologies Used

| Layer | Technologies |
| --- | --- |
| **Backend & API** | Python 3.12, Flask, Flask-CORS |
| **NLP & ML** | NLTK (`punkt_tab`, `stopwords`, `wordnet`, `vader_lexicon`), Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `cosine_similarity`), NumPy |
| **Frontend** | React.js 18, Vite 6, JavaScript (ES6+), HTML5, CSS3, Lucide React Icons |
| **Storage** | JSON files (`faqs.json`, `conversations.json`, `analytics_logs.json`) & Python dictionaries |
| **Testing** | Pytest, Flask Test Client |

---

## 4. Key Features

- **Real-Time NLP Pipeline**: Lowercasing, multilingual term bridging, tokenization (`word_tokenize`), stopword removal, acronym expansion, and WordNet lemmatization.
- **Intent Recognition**: Hybrid Scikit-learn TF-IDF + Logistic Regression classifier (`greeting`, `farewell`, `thanks`, `help`, `followup_repeat`, `followup_example`, `followup_more`, `ask_doubt`).
- **TF-IDF + Cosine Similarity Matching**: Unigram + bigram TF-IDF indexing with keyword coverage calibration and confidence scoring (`0–99%`).
- **Confidence-Gated Fallbacks**: Unknown or out-of-scope queries (e.g., *"What is quantum computing?"*) fall back politely instead of hallucinating wrong answers.
- **Conversation Context & Follow-ups**: Tracks active `session_id`, `last_topic`, `last_faq_id`, and `last_question` to resolve follow-up questions seamlessly.
- **Sentiment Analysis**: NLTK VADER + EN/TA/HI lexicon analyzer that adapts tone when students feel stuck or frustrated.
- **Multi-Language Support**: Supports English, Tamil (`தமிழ்`), and Hindi (`हिन्दी`) inputs and localized conversational framing.
- **84-FAQ Knowledge Base**: 7 core topics with **12 FAQs per topic** (`Python Programming`, `Machine Learning`, `Deep Learning`, `Data Science`, `Natural Language Processing`, `Artificial Intelligence`, `Internship & Career`), complete with examples and simplified explanations.
- **Modern Chatbot UI**: Sidebar conversation search & history, Dark/Light theme toggle, animated typing indicator, practical code example cards with copy buttons, quick follow-up chips, and responsive mobile/desktop layout.
- **Admin Analytics Dashboard**: Tracks total queries, total conversations, success rate, top asked topics, sentiment/language distributions, unknown questions, and recent query activity.

---

## 5. Project Architecture

```text
React + Vite Frontend (port 5173)
   │  REST JSON (/api/* via Vite proxy)
   ▼
Flask REST API (backend/app.py, port 5000)
   │
   ▼
DoubtAssistantEngine (backend/chatbot/engine.py)
   ├── NLPPreprocessor        (language detection, EN/TA/HI bridging, tokenize, stopwords, lemmatize)
   ├── SentimentAnalyzer      (NLTK VADER + EN/TA/HI sentiment lexicons)
   ├── IntentClassifier       (TF-IDF + LogisticRegression + conversational guards)
   ├── ContextManager         (conversations.json, multi-turn & pronoun follow-up resolution)
   ├── TfidfVectorizerWrapper (Scikit-learn unigram/bigram TF-IDF over faqs.json)
   ├── SimilarityMatcher      (Cosine similarity + keyword calibration + 0.22 confidence threshold)
   ├── ResponseGenerator      (Localized EN/TA/HI replies, examples, follow-ups, fallbacks)
   └── AnalyticsLogger        (analytics_logs.json + Admin Dashboard aggregations)
```

---

## 6. Folder Structure

```text
e:\TASK 4\
├── .gitignore
├── README.md
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── analytics/
│   │   ├── __init__.py
│   │   └── logger.py
│   ├── chatbot/
│   │   ├── __init__.py
│   │   ├── context_manager.py
│   │   ├── engine.py
│   │   └── response_generator.py
│   ├── data/
│   │   ├── analytics_logs.json
│   │   └── conversations.json
│   ├── knowledge_base/
│   │   ├── __init__.py
│   │   ├── faqs.json
│   │   └── kb_manager.py
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── intent_classifier.py
│   │   ├── preprocessor.py
│   │   ├── sentiment.py
│   │   ├── similarity.py
│   │   └── vectorizer.py
│   └── tests/
│       └── test_assistant.py
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.css
        ├── App.jsx
        ├── main.jsx
        ├── api/
        │   └── client.js
        ├── components/
        │   ├── Header.jsx
        │   ├── MessageBubble.jsx
        │   ├── Sidebar.jsx
        │   ├── TypingIndicator.jsx
        │   └── WelcomeView.jsx
        └── pages/
            ├── AnalyticsDashboard.jsx
            └── TopicsExplorer.jsx
```

---

## 7. Installation & Setup Instructions

### Prerequisites
- **Python 3.10+** (verified on Python 3.12.10)
- **Node.js 18+ & npm** (verified on Node.js v26.14.0 LTS)

### Backend Setup

```bash
cd backend
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Install dependencies:
pip install -r requirements.txt
# Download NLTK corpora into backend/nltk_data (optional if already downloaded globally):
python -c "import nltk; [nltk.download(p, download_dir='./nltk_data') for p in ['punkt_tab', 'stopwords', 'wordnet', 'omw-1.4', 'vader_lexicon']]"
```

### Frontend Setup

```bash
cd frontend
npm install
```

---

## 8. How to Run the Application

Open **two terminals**:

**Terminal 1 — Start Python Flask Backend (`http://127.0.0.1:5000`):**
```bash
cd backend
python app.py
```

**Terminal 2 — Start React Vite Frontend (`http://localhost:5173`):**
```bash
cd frontend
npm run dev
```

Then open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:5000`.

### Running Automated Tests

```bash
python -m pytest backend/tests/test_assistant.py -v
```

---

## 9. API Documentation

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Returns service health, KB FAQ count, topics, and active NLTK capabilities. |
| `GET` | `/api/topics` | Returns all 7 topics with FAQ counts, sample questions, and suggested prompts. |
| `POST` | `/api/conversations` | Creates a new conversation session (`{ "language": "en" \| "ta" \| "hi" }`). |
| `POST` | `/api/chat` | Processes a user message (`{ "message": "...", "session_id": "...", "language": "en" }`) and returns reply, confidence, topic, intent, sentiment, example, and suggestions. |
| `GET` | `/api/history` | Fetches conversation list and active session messages (supports `?session_id=...`). |
| `DELETE` | `/api/history` | Deletes a single session (`?session_id=...`) or clears all history (`?all=true`). |
| `GET` | `/api/analytics` | Returns aggregated dashboard metrics, top topics, sentiment/language counts, unknown questions, and recent activity. |

---

## 10. Sample Chatbot Questions

- *"Hello!"*
- *"What is Python?"*
- *"Explain Python data types."*
- *"What is Machine Learning?"*
- *"What is supervised learning?"*
- *"What is Deep Learning?"*
- *"What is a neural network?"*
- *"What is NLP?"*
- *"What is tokenization?"*
- *"What is Data Science?"*
- *"What is EDA?"*
- *"Is this internship free?"*
- *"Can you explain that again?"* (follow-up)
- *"What is quantum computing?"* (unknown fallback test)
- *"பைத்தான் என்றால் என்ன?"* (Tamil)
- *"मशीन लर्निंग क्या है?"* (Hindi)

---

## 11. Screenshots

> Run the application locally (`http://localhost:5173`) and capture screenshots of the following views for final internship submission:
> - **Chat Workspace (Dark & Light Themes)**: Main doubt-clarification interface with confidence pills, code examples, and follow-up chips.
> - **Knowledge Base Explorer**: 7-topic interactive FAQ directory.
> - **Admin Analytics Dashboard**: KPI cards, topic frequency bars, unknown questions log, and recent activity table.

---

## 12. Future Enhancements

- Hybrid dense vector embeddings (Sentence-BERT / FAISS) alongside TF-IDF for deeper semantic paraphrase matching.
- Dynamic FAQ authoring panel inside the Admin Dashboard to convert logged unknown questions into new KB entries with one click.
- Full neural machine translation or native multilingual FAQ body translations for Tamil and Hindi.
- Exportable PDF/Markdown study notes from any conversation session.
