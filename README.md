# 🎬 CineMatch — Movie Recommendation System

A Data Science project built with Python & Flask.

## Project Structure
```
dsproject/
├── app.py              ← Flask backend
├── recommender.py      ← ML models
├── analysis.py         ← Graphs & EDA
├── requirements.txt    ← Libraries
└── templates/
    └── index.html      ← Frontend UI
```

## Setup & Run

### Step 1 — Install libraries
```bash
pip install -r requirements.txt
```

### Step 2 — Run web app
```bash
python app.py
```
Open browser → http://127.0.0.1:5000

### Step 3 — Generate graphs (optional)
```bash
python analysis.py
```

## Features
- 🎬 Content-Based Filtering (TF-IDF + Cosine Similarity)
- 👥 Collaborative Filtering (User-Item Matrix)
- 🔀 Hybrid Recommender (weighted blend)
- 🗂 Browse & filter all movies
