# Ecommerce Review Relevance Ranking & Sentiment Intelligence System

![Status](https://img.shields.io/badge/Status-Development-blue)
![Python](https://img.shields.io/badge/Python-3.9%2B-green)
![License](https://img.shields.io/badge/License-MIT-purple)

**A production-grade, research-backed Machine Learning system for ranking ecommerce reviews using Pairwise Learning to Rank (LTR), Sentiment Analysis, and NLP-based feature engineering.**

---

## 📖 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Architecture](#-architecture)
4. [Methodology](#-methodology)
5. [Installation & Usage](#-installation--usage)
6. [API Reference](#-api-reference)

---

## 🎯 Project Overview

In the ecommerce domain, a single product can have thousands of reviews. Users rarely scroll past the first few. Therefore, **Review Ranking** is critical—it determines which reviews a user sees first. A naive approach sorts by "Most Recent" or "Highest Rated", but this often hides detailed, helpful, or balanced reviews behind one-line 5-star praise or 1-star rants.

This system implements a **Learning to Rank (LTR)** approach, specifically **Pairwise Ranking**, to intelligently order reviews based on their estimated "helpfulness" and "relevance". It combines advanced text preprocessing, gibberish detection, and sentiment analysis to identify high-quality content.

---

## 🔍 Problem Understanding & Literature Survey

### Why Review Ranking Matters
- **Conversion Rate**: Higher quality reviews displayed prominently increase user trust and conversion.
- **Information Retrieval**: Users want to extract key info (pros/cons) quickly without wading through low-effort content.
- **Bias Mitigation**: Simple "Vote" sorting is biased by "First Mover Advantage" (early reviews get more votes). LTR models can predict helpfulness for *new* reviews instantly.

### Traditional vs. Learning to Rank
- **Heuristic (Traditional)**: Sort by `helpful_votes` or `rating`. Flawed because new reviews have 0 votes.
- **Pointwise LTR**: Regress a score (0-1) for each review independent of others. Good, but doesn't capture relative order well.
- **Pairwise LTR** (Our Approach): Classify which of two reviews is "better". The model minimizes the number of disordered pairs. This is the industry standard for search and ranking (e.g., RankNet, LambdaMART).
- **Listwise LTR**: Optimizes the entire list order directly (e.g., NDCG). Computationally expensive.

### Why Pairwise Ranking?
Pairwise ranking is a practical balance between performance and complexity. By training a model to answer "Is Review A more helpful than Review B?", we can derive a global ranking even for reviews with similar feature sets.

### The Role of Sentiment & Textual Richness
- **Sentiment**: Extremely positive/negative reviews are often biased. Balanced or nuanced reviews often contain more information.
- **Textual Richness**: Length, readability (Flesch-Kincaid), and vocabulary diversity (TF-IDF unique ratio) are strong proxies for review effort and quality.

---

## 🏗 Architecture

```mermaid
graph TD
    A[Raw Reviews] --> B(Preprocessing Pipeline);
    B --> C{Gibberish & Profanity Filter};
    C -- Valid --> D[Feature Engineering];
    C -- Garbage --> Z[Discard];
    D --> E[Sentiment Analysis];
    D --> F[Relevance Features];
    E & F --> G[Pairwise Transformer];
    G --> H[Random Forest Ranker];
    H --> I[Sorted Review List];
    I --> J[Production API];
```

---

## 🚀 Methodology

### Phase 1: Preprocessing (The Cleaner)
- **Language Detection**: Filter non-English.
- **Gibberish Detection**: Markov-chain based model to flag random keystrokes (e.g., "asdf jkl").
- **Profanity Filter**: Clean toxic content.
- **Text Normalization**: Lemmatization, stopword removal.

### Phase 2: Feature Engineering (The Intelligence)
- **Sentiment**: Polarity (-1 to 1) and Subjectivity.
- **Readability**: Flesch reading ease score.
- **Review Age**: Correcting for vote accumulation over time.
- **TF-IDF**: Capturing information density.

### Phase 3: Modeling (The Ranker)
- **Target**: `Relevance Score` derived from `helpful_votes`, `total_votes`, and `rating`.
- **Approach**: Transform single review features $X_A, X_B$ into interaction features $X_{diff} = X_A - X_B$.
- **Model**: Random Forest Classifier trained to predict if $A > B$.

---

## 🛠 Installation & Usage

### Prerequisites
- Python 3.9+
- Pip
- Virtual Environment (recommended)

### Setup
```bash
git clone https://github.com/yourusername/ecommerce_review_ranker.git
cd ecommerce_review_ranker
pip install -r requirements.txt
```

### Running the Streamlit Frontend
```bash
streamlit run app/streamlit_app.py
```

### Running the Inference API
```bash
uvicorn app.inference_api:app --reload
```
---

## 📄 License
MIT
