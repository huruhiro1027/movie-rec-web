
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import math
from pathlib import Path
from markupsafe import Markup

app = Flask(__name__)
CORS(app)

DATA_DIR = Path(__file__).parent / "data"
MOVIES_PATH = DATA_DIR / "movies_100k.csv"
RATINGS_PATH = DATA_DIR / "ratings_100k.csv"

GENRES = [
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime",
    "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
    "Romance","Sci-Fi","Thriller","War","Western"
]

_movies = None
_stats = None
_vectors = None

def load_data():
    global _movies, _stats, _vectors
    m = pd.read_csv(MOVIES_PATH, sep="|", header=None, engine="python", skiprows=1)
    m = m.rename(columns={0:"movie_id",1:"title"})
    for i,g in enumerate(GENRES):
        idx = 5+i
        m[g] = pd.to_numeric(m[idx], errors="coerce").fillna(0).astype(int) if idx in m.columns else 0
    movies = m[["movie_id","title"]+GENRES]

    r = pd.read_csv(RATINGS_PATH)
    movie_col = r.columns[1]
    rating_col = r.columns[2]
    grp = r.groupby(movie_col)[rating_col].agg(["count","sum","mean"]).reset_index()
    grp.columns = ["movie_id","cnt","sum_rating","avg"]

    C = grp["sum_rating"].sum()/grp["cnt"].sum()
    m_min = 50
    grp["weighted"] = (grp["cnt"]/(grp["cnt"]+m_min))*grp["avg"] + (m_min/(grp["cnt"]+m_min))*C

    stats = grp.set_index("movie_id")[["cnt","avg","weighted"]].to_dict(orient="index")
    vectors = {int(row.movie_id): [int(row[g]) for g in GENRES] for _,row in movies.iterrows()}

    _movies, _stats, _vectors = movies, stats, vectors

def cosine(a,b):
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0.0

@app.before_request
def init():
    load_data()

@app.get("/")
def index():
    options_list = [f'<option value="{row["movie_id"]}">{row["title"]}</option>' for _, row in _movies.iterrows()]
    movies_option = "\n".join(options_list)
    return render_template("index.html", movies=Markup(movies_option))


from flask import request, jsonify, render_template
from markupsafe import Markup

@app.route("/", methods=["GET", "POST"])
def recommend():
    if request.method == "GET":
        return render_template(
            "index.html",
            movies=movies_html
        )

    raw_ids = [
        request.form.get("select1"),
        request.form.get("select2"),
        request.form.get("select3"),
    ]

    # 未選択チェック
    if any(x in (None, "", "__none__") for x in raw_ids):
        return render_template(
            "index.html",
            movies=movies_html,
            error="映画は必ず3件すべて選択してください"
        )

    try:
        selected_ids = [int(x) for x in raw_ids]
    except ValueError:
        return render_template(
            "index.html",
            movies=movies_html,
            error="不正な入力です"
        )

    # 重複チェック
    if len(set(selected_ids)) != 3:
        return render_template(
            "index.html",
            movies=movies_html,
            error="同じ映画は選択できません"
        )

    # ===== 推薦処理 =====
    profile = [0] * len(GENRES)
    for mid in selected_ids:
        vec = _vectors.get(mid)
        if vec:
            profile = [p + v for p, v in zip(profile, vec)]

    scored = []
    max_w = max((v["weighted"] for v in _stats.values()), default=1)

    for mid, vec in _vectors.items():
        if mid in selected_ids:
            continue
        sim = cosine(profile, vec)
        st = _stats.get(mid, {"weighted": 0})
        score = 0.75 * sim + 0.25 * (st["weighted"] / max_w)
        scored.append((mid, score))

    ids = [mid for mid, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:5]]
    rows = _movies[_movies.movie_id.isin(ids)][["movie_id", "title"]]

    result_html = "\n".join(f"<div>{row['title']}</div>" for _, row in rows.iterrows())
    return render_template("result.html", result=Markup(result_html))

if __name__ == "__main__":
    app.run(debug=True)
