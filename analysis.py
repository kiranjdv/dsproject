"""
📊 Movie Recommender — Visualizations & EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from recommender import MOVIES, RATINGS_DF, ContentBasedRecommender
import warnings
warnings.filterwarnings("ignore")

plt.style.use("dark_background")
COLORS = ["#E50914", "#F5C518", "#00B4D8", "#06D6A0", "#FFB703", "#8338EC"]

def plot_all():
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor("#0D0D0D")
    fig.suptitle("🎬 Movie Recommendation System — Data Analysis",
                 fontsize=22, fontweight="bold", color="white", y=0.98)

    # ── 1. Rating Distribution ──
    ax1 = fig.add_subplot(3, 3, 1)
    ax1.set_facecolor("#1A1A1A")
    ax1.hist(MOVIES["rating"], bins=8, color="#E50914", edgecolor="#333", alpha=0.9)
    ax1.set_title("Rating Distribution", color="white", fontsize=13, pad=10)
    ax1.set_xlabel("Rating", color="#aaa")
    ax1.set_ylabel("Count", color="#aaa")
    ax1.tick_params(colors="white")
    for spine in ax1.spines.values(): spine.set_color("#333")

    # ── 2. Top 10 Movies by Rating ──
    ax2 = fig.add_subplot(3, 3, 2)
    ax2.set_facecolor("#1A1A1A")
    top10 = MOVIES.nlargest(10, "rating")
    bars = ax2.barh(top10["title"], top10["rating"], color=COLORS * 2, alpha=0.9)
    ax2.set_title("Top 10 Movies by Rating", color="white", fontsize=13, pad=10)
    ax2.set_xlabel("Rating", color="#aaa")
    ax2.tick_params(colors="white", labelsize=8)
    ax2.set_xlim(7, 10)
    for bar, val in zip(bars, top10["rating"]):
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                 f"{val}", va="center", color="white", fontsize=8)
    for spine in ax2.spines.values(): spine.set_color("#333")

    # ── 3. Genre Count ──
    ax3 = fig.add_subplot(3, 3, 3)
    ax3.set_facecolor("#1A1A1A")
    all_genres = []
    for g in MOVIES["genres"]:
        all_genres.extend(g.split())
    genre_counts = pd.Series(all_genres).value_counts().head(8)
    wedges, texts, autotexts = ax3.pie(
        genre_counts, labels=genre_counts.index,
        autopct="%1.0f%%", colors=COLORS * 2,
        textprops={"color": "white", "fontsize": 8},
        pctdistance=0.8
    )
    ax3.set_title("Genre Distribution", color="white", fontsize=13, pad=10)

    # ── 4. Movies per Year ──
    ax4 = fig.add_subplot(3, 3, 4)
    ax4.set_facecolor("#1A1A1A")
    year_counts = MOVIES["year"].value_counts().sort_index()
    ax4.bar(year_counts.index, year_counts.values, color="#00B4D8", alpha=0.85, width=1.5)
    ax4.set_title("Movies per Year", color="white", fontsize=13, pad=10)
    ax4.set_xlabel("Year", color="#aaa")
    ax4.set_ylabel("Count", color="#aaa")
    ax4.tick_params(colors="white", labelsize=8)
    for spine in ax4.spines.values(): spine.set_color("#333")

    # ── 5. User Ratings Heatmap ──
    ax5 = fig.add_subplot(3, 3, (5, 6))
    ax5.set_facecolor("#1A1A1A")
    short_titles = [t[:15] + "…" if len(t) > 15 else t for t in RATINGS_DF.columns]
    sns.heatmap(
        RATINGS_DF.rename(columns=dict(zip(RATINGS_DF.columns, short_titles))),
        ax=ax5, cmap="YlOrRd", linewidths=0.3, linecolor="#222",
        cbar_kws={"shrink": 0.8}, annot=False
    )
    ax5.set_title("User–Movie Ratings Heatmap", color="white", fontsize=13, pad=10)
    ax5.tick_params(colors="white", labelsize=7)
    ax5.set_ylabel("Users", color="#aaa")

    # ── 6. Content Similarity Heatmap ──
    ax6 = fig.add_subplot(3, 3, 7)
    ax6.set_facecolor("#1A1A1A")
    cb = ContentBasedRecommender(MOVIES)
    short = [t[:10] + "…" if len(t) > 10 else t for t in MOVIES["title"]]
    sim_df = pd.DataFrame(cb.sim_matrix, index=short, columns=short)
    sns.heatmap(sim_df, ax=ax6, cmap="magma", linewidths=0,
                xticklabels=True, yticklabels=True,
                cbar_kws={"shrink": 0.8})
    ax6.set_title("Content Similarity Matrix", color="white", fontsize=13, pad=10)
    ax6.tick_params(colors="white", labelsize=6)

    # ── 7. User Similarity ──
    ax7 = fig.add_subplot(3, 3, 8)
    ax7.set_facecolor("#1A1A1A")
    from sklearn.metrics.pairwise import cosine_similarity
    user_sim = cosine_similarity(RATINGS_DF.values)
    user_sim_df = pd.DataFrame(user_sim, index=RATINGS_DF.index, columns=RATINGS_DF.index)
    sns.heatmap(user_sim_df, ax=ax7, cmap="Blues", annot=True, fmt=".2f",
                linewidths=0.3, linecolor="#222", annot_kws={"size": 7},
                cbar_kws={"shrink": 0.8})
    ax7.set_title("User Similarity Matrix", color="white", fontsize=13, pad=10)
    ax7.tick_params(colors="white", labelsize=8)

    # ── 8. Average Rating per Genre ──
    ax8 = fig.add_subplot(3, 3, 9)
    ax8.set_facecolor("#1A1A1A")
    genre_rating = {}
    for _, row in MOVIES.iterrows():
        for g in row["genres"].split():
            genre_rating.setdefault(g, []).append(row["rating"])
    genre_avg = {g: np.mean(v) for g, v in genre_rating.items() if len(v) >= 2}
    genre_avg = dict(sorted(genre_avg.items(), key=lambda x: x[1], reverse=True))
    ax8.barh(list(genre_avg.keys()), list(genre_avg.values()),
             color=COLORS * 3, alpha=0.85)
    ax8.set_title("Avg Rating per Genre", color="white", fontsize=13, pad=10)
    ax8.set_xlabel("Avg Rating", color="#aaa")
    ax8.tick_params(colors="white", labelsize=9)
    ax8.set_xlim(7, 9.5)
    for spine in ax8.spines.values(): spine.set_color("#333")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("movie_analysis.png", dpi=150,
                bbox_inches="tight", facecolor="#0D0D0D")
    print("✅ Analysis chart saved: movie_analysis.png")
    plt.show()
    plt.close()

if __name__ == "__main__":
    plot_all()
