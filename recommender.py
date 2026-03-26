"""
🎬 Movie Recommendation System — TMDB Dataset
"""

import pandas as pd
import numpy as np
import ast, os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def safe_parse(val):
    try: return ast.literal_eval(val)
    except: return []

def load_data():
    movies  = pd.read_csv(os.path.join(DATA_DIR, "tmdb_5000_movies.csv"))
    credits = pd.read_csv(os.path.join(DATA_DIR, "tmdb_5000_credits.csv"))
    movies  = movies.merge(credits[["title","cast","crew"]], on="title", how="left")

    movies["genres_list"]   = movies["genres"].apply(lambda x: [g["name"] for g in safe_parse(x)])
    movies["keywords_list"] = movies["keywords"].apply(lambda x: [k["name"] for k in safe_parse(x)])
    movies["cast_list"]     = movies["cast"].apply(lambda x: [c["name"] for c in safe_parse(x)][:3])
    movies["crew_list"]     = movies["crew"].apply(lambda x: [c["name"] for c in safe_parse(x) if c.get("job")=="Director"])

    def clean(lst): return [str(i).replace(" ","").lower() for i in lst]

    movies["tags"] = (
        movies["genres_list"].apply(clean) +
        movies["keywords_list"].apply(lambda x: clean(x[:5])) +
        movies["cast_list"].apply(clean) +
        movies["crew_list"].apply(clean)
    )
    movies["tags"]       = movies["tags"].apply(lambda x: " ".join(x))
    movies["overview"]   = movies["overview"].fillna("")
    movies["tags"]       = movies["tags"] + " " + movies["overview"].str.lower()
    movies["genres_str"] = movies["genres_list"].apply(lambda x: " ".join(x))
    movies["year"]       = pd.to_datetime(movies["release_date"], errors="coerce").dt.year.fillna(0).astype(int)
    movies["rating"]     = movies["vote_average"].round(1)
    movies = movies[["id","title","genres_str","genres_list","rating","year","overview","tags","popularity"]]
    return movies.dropna(subset=["title"]).drop_duplicates("title").reset_index(drop=True)

try:
    MOVIES = load_data()
    print(f"✅ TMDB dataset loaded: {len(MOVIES)} movies")
except Exception as e:
    print(f"⚠️  Data load error: {e}")
    MOVIES = pd.DataFrame(columns=["id","title","genres_str","genres_list","rating","year","overview","tags","popularity"])

def build_similarity():
    if MOVIES.empty: return np.array([])
    cv = CountVectorizer(max_features=5000, stop_words="english")
    mat = cv.fit_transform(MOVIES["tags"].fillna(""))
    return cosine_similarity(mat)

CONTENT_SIM = build_similarity()
if CONTENT_SIM.size: print("✅ Similarity matrix ready!")

def build_ratings(n_movies=200, n_users=50):
    np.random.seed(42)
    top = MOVIES.nlargest(n_movies, "popularity")["title"].tolist()
    R   = np.zeros((n_users, len(top)))
    for u in range(n_users):
        for m, t in enumerate(top):
            if np.random.rand() < 0.3:
                base = MOVIES[MOVIES["title"]==t]["rating"].values
                base = float(base[0]) if len(base) else 6.0
                R[u,m] = round(np.clip(base + np.random.normal(0,0.8),1,10),1)
    return pd.DataFrame(R, columns=top, index=[f"User_{i+1}" for i in range(n_users)])

if not MOVIES.empty:
    RATINGS_DF = build_ratings()
    USER_SIM   = pd.DataFrame(cosine_similarity(RATINGS_DF.values), index=RATINGS_DF.index, columns=RATINGS_DF.index)
    print(f"✅ Ratings matrix: {RATINGS_DF.shape}")
else:
    RATINGS_DF = pd.DataFrame()
    USER_SIM   = pd.DataFrame()

EMOJI_MAP = {"Action":"💥","Drama":"🎭","Comedy":"😂","Romance":"❤️","Thriller":"😱",
             "Science Fiction":"🚀","Horror":"👻","Adventure":"🗺️","Animation":"✨",
             "Crime":"🔫","Fantasy":"🧙","Family":"👨‍👩‍👧","Mystery":"🔍","Music":"🎵",
             "History":"📜","War":"⚔️","Western":"🤠","Documentary":"🎥"}

def genre_badges(lst):
    return [{"name":g,"emoji":EMOJI_MAP.get(g,"🎬")} for g in lst[:4]]

def fmt(row):
    ov = str(row["overview"])
    return ov[:150]+"..." if len(ov)>150 else ov

def content_recommend(title, n=8):
    m = MOVIES[MOVIES["title"].str.lower()==title.lower()]
    if m.empty: m = MOVIES[MOVIES["title"].str.lower().str.contains(title.lower(), na=False)]
    if m.empty or not CONTENT_SIM.size: return []
    idx    = m.index[0]
    scores = sorted(enumerate(CONTENT_SIM[idx]), key=lambda x:x[1], reverse=True)
    top    = [s for s in scores if s[0]!=idx][:n]
    out = []
    for i,score in top:
        r = MOVIES.iloc[i]
        out.append({"title":r["title"],"genres":r["genres_str"],"badges":genre_badges(r["genres_list"]),
                    "rating":r["rating"],"year":int(r["year"]),"overview":fmt(r),
                    "similarity":round(score*100,1),"popularity":round(float(r["popularity"]),1)})
    return out

def collab_recommend(user, n=8):
    if RATINGS_DF.empty or user not in RATINGS_DF.index: return []
    sim_users = USER_SIM[user].drop(user).sort_values(ascending=False).head(5).index
    seen      = set(RATINGS_DF.loc[user][RATINGS_DF.loc[user]>0].index)
    scores    = {}
    for su in sim_users:
        w = USER_SIM.loc[user,su]
        for movie,rating in RATINGS_DF.loc[su].items():
            if rating>0 and movie not in seen:
                scores[movie] = scores.get(movie,0) + w*rating
    if not scores: return []
    out = []
    for title,score in sorted(scores.items(),key=lambda x:x[1],reverse=True)[:n]:
        r = MOVIES[MOVIES["title"]==title]
        if r.empty: continue
        r = r.iloc[0]
        out.append({"title":r["title"],"genres":r["genres_str"],"badges":genre_badges(r["genres_list"]),
                    "rating":r["rating"],"year":int(r["year"]),"overview":fmt(r),"predicted_score":round(score,1)})
    return out

def hybrid_recommend(user, liked_movie, n=8, alpha=0.5):
    cb     = content_recommend(liked_movie, n=20)
    cf     = collab_recommend(user, n=20)
    cb_map = {r["title"]:r["similarity"]/100 for r in cb}
    cf_map = {r["title"]:r["predicted_score"] for r in cf}
    titles = set(cb_map)|set(cf_map)
    if not titles: return []
    scaler  = MinMaxScaler()
    cb_norm = scaler.fit_transform(np.array([cb_map.get(t,0) for t in titles]).reshape(-1,1)).flatten()
    cf_norm = scaler.fit_transform(np.array([cf_map.get(t,0) for t in titles]).reshape(-1,1)).flatten()
    hybrid  = {t:round(alpha*cb+(1-alpha)*cf,3) for t,cb,cf in zip(titles,cb_norm,cf_norm)}
    out = []
    for title,score in sorted(hybrid.items(),key=lambda x:x[1],reverse=True)[:n]:
        r = MOVIES[MOVIES["title"]==title]
        if r.empty: continue
        r = r.iloc[0]
        out.append({"title":r["title"],"genres":r["genres_str"],"badges":genre_badges(r["genres_list"]),
                    "rating":r["rating"],"year":int(r["year"]),"overview":fmt(r),"hybrid_score":score})
    return out

def get_stats():
    if MOVIES.empty: return {"total_movies":0,"total_users":0,"avg_rating":0,"top_movie":"N/A"}
    return {"total_movies":len(MOVIES),"total_users":len(RATINGS_DF) if not RATINGS_DF.empty else 0,
            "avg_rating":round(float(MOVIES["rating"].mean()),2),
            "top_movie":MOVIES.loc[MOVIES["rating"].idxmax(),"title"]}