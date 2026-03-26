from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from recommender import (MOVIES, RATINGS_DF, content_recommend,
                         collab_recommend, hybrid_recommend, get_stats)

app = Flask(__name__)

@app.route("/")
def index():
    movies_list = []
    for _, row in MOVIES.head(100).iterrows():
        movies_list.append({
            "title":  row["title"],
            "genres": row["genres_str"],
            "badges": [{"name": g, "emoji": "🎬"} for g in row["genres_list"][:3]],
            "rating": row["rating"],
            "year":   int(row["year"])
        })
    users      = RATINGS_DF.index.tolist() if not RATINGS_DF.empty else []
    all_titles = MOVIES["title"].tolist()
    return render_template("index.html",
                           movies=movies_list,
                           all_titles=all_titles,
                           users=users,
                           stats=get_stats())

@app.route("/api/content", methods=["POST"])
def api_content():
    data = request.json
    return jsonify({"results": content_recommend(data.get("title", ""), n=8), "type": "content"})

@app.route("/api/collab", methods=["POST"])
def api_collab():
    data = request.json
    return jsonify({"results": collab_recommend(data.get("user", ""), n=8), "type": "collab"})

@app.route("/api/hybrid", methods=["POST"])
def api_hybrid():
    data = request.json
    return jsonify({"results": hybrid_recommend(data.get("user", ""), data.get("title", ""), n=8), "type": "hybrid"})

@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").lower()
    if not q: return jsonify([])
    results = MOVIES[MOVIES["title"].str.lower().str.contains(q, na=False)]["title"].head(10).tolist()
    return jsonify(results)

# ── NEW: Analysis Data API ──
@app.route("/api/analysis")
def api_analysis():
    # Rating distribution
    bins   = [0, 4, 5, 6, 7, 8, 9, 10]
    labels = ["<4", "4-5", "5-6", "6-7", "7-8", "8-9", "9-10"]
    MOVIES["rating_bin"] = pd.cut(MOVIES["rating"], bins=bins, labels=labels)
    rating_dist = MOVIES["rating_bin"].value_counts().sort_index()
    rating_dist = {"labels": labels, "values": [int(rating_dist.get(l, 0)) for l in labels]}

    # Genre popularity
    genre_counts = {}
    for gl in MOVIES["genres_list"]:
        for g in gl:
            genre_counts[g] = genre_counts.get(g, 0) + 1
    genre_counts = dict(sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:12])

    # Avg rating per genre
    genre_ratings = {}
    for _, row in MOVIES.iterrows():
        for g in row["genres_list"]:
            genre_ratings.setdefault(g, []).append(row["rating"])
    genre_avg = {g: round(float(np.mean(v)), 2) for g, v in genre_ratings.items() if len(v) >= 5}
    genre_avg = dict(sorted(genre_avg.items(), key=lambda x: x[1], reverse=True)[:10])

    # Movies per year
    year_counts = MOVIES[MOVIES["year"] > 1980]["year"].value_counts().sort_index()
    year_data   = {"labels": [int(y) for y in year_counts.index.tolist()],
                   "values": year_counts.values.tolist()}

    return jsonify({
        "rating_dist": rating_dist,
        "genre_counts": {"labels": list(genre_counts.keys()), "values": list(genre_counts.values())},
        "genre_avg":    {"labels": list(genre_avg.keys()),    "values": list(genre_avg.values())},
        "year_data":    year_data
    })

# ── NEW: Trending API ──
@app.route("/api/trending")
def api_trending():
    top_popular  = MOVIES.nlargest(10, "popularity")[["title","genres_str","rating","year","popularity","genres_list"]].copy()
    top_rated    = MOVIES[MOVIES["rating"] >= 7].nlargest(10, "rating")[["title","genres_str","rating","year","popularity","genres_list"]].copy()
    recent       = MOVIES[MOVIES["year"] >= 2010].nlargest(10, "popularity")[["title","genres_str","rating","year","popularity","genres_list"]].copy()

    EMOJI_MAP = {"Action":"💥","Drama":"🎭","Comedy":"😂","Romance":"❤️","Thriller":"😱",
                 "Science Fiction":"🚀","Horror":"👻","Adventure":"🗺️","Animation":"✨",
                 "Crime":"🔫","Fantasy":"🧙","Family":"👨‍👩‍👧"}

    def to_list(df):
        rows = []
        for _, r in df.iterrows():
            badges = [{"name": g, "emoji": EMOJI_MAP.get(g, "🎬")} for g in r["genres_list"][:3]]
            rows.append({"title": r["title"], "genres": r["genres_str"],
                         "rating": r["rating"], "year": int(r["year"]),
                         "popularity": round(float(r["popularity"]), 1), "badges": badges})
        return rows

    return jsonify({"popular": to_list(top_popular),
                    "top_rated": to_list(top_rated),
                    "recent": to_list(recent)})

# ── NEW: Evaluation API ──
@app.route("/api/evaluation")
def api_evaluation():
    from sklearn.metrics.pairwise import cosine_similarity as cs

    # Content-based: Precision@K
    test_cases = [
        ("The Dark Knight",        ["Batman Begins", "Iron Man", "The Avengers", "Inception"]),
        ("Toy Story",              ["A Bug's Life", "Finding Nemo", "Monsters, Inc.", "Up"]),
        ("The Godfather",          ["Goodfellas", "Scarface", "Pulp Fiction", "Casino"]),
        ("Interstellar",           ["Gravity", "The Martian", "Inception", "2001: A Space Odyssey"]),
        ("Avengers: Age of Ultron",["Iron Man", "Thor", "Captain America", "Guardians of the Galaxy"]),
    ]
    cb_scores = []
    for movie, relevant in test_cases:
        recs = content_recommend(movie, n=5)
        hits = sum(1 for r in recs if r["title"] in relevant)
        cb_scores.append({"movie": movie, "precision": round(hits / 5, 2),
                          "hits": hits, "recommended": [r["title"] for r in recs[:5]]})

    avg_cb = round(float(np.mean([s["precision"] for s in cb_scores])), 2)

    # Collaborative: coverage & avg predicted score
    cf_scores = []
    for user in RATINGS_DF.index[:10]:
        recs = collab_recommend(user, n=5)
        cf_scores.append({"user": user, "num_recs": len(recs),
                          "avg_score": round(float(np.mean([r["predicted_score"] for r in recs])), 2) if recs else 0})

    avg_coverage = round(float(np.mean([s["num_recs"] for s in cf_scores])) / 5, 2)

    # User similarity stats
    if not RATINGS_DF.empty:
        sim_matrix = cs(RATINGS_DF.values)
        np.fill_diagonal(sim_matrix, 0)
        avg_sim = round(float(sim_matrix.mean()), 3)
        max_sim = round(float(sim_matrix.max()), 3)
    else:
        avg_sim = max_sim = 0

    return jsonify({
        "content_based": {"scores": cb_scores, "avg_precision": avg_cb},
        "collaborative": {"scores": cf_scores, "avg_coverage": avg_coverage,
                          "avg_user_similarity": avg_sim, "max_user_similarity": max_sim},
        "dataset_info":  {"total_movies": len(MOVIES), "total_users": len(RATINGS_DF),
                          "total_ratings": int((RATINGS_DF > 0).sum().sum()),
                          "sparsity": round(1 - (RATINGS_DF > 0).sum().sum() / (RATINGS_DF.shape[0] * RATINGS_DF.shape[1]), 3)}
    })

if __name__ == "__main__":
    print("\n🎬 CineMatch running...")
    print("🌐 Open browser: http://127.0.0.1:5000\n")
    app.run(debug=True)