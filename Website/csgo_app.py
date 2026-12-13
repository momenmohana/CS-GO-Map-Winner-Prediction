"""
CS:GO Map Winner Prediction API
Run: python csgo_app.py
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle, pandas as pd, numpy as np

app = Flask(__name__)
CORS(app)

with open("csgo_model.pkl", "rb") as f:
    d = pickle.load(f)
model         = d["model"]
scaler        = d["scaler"]
feature_cols  = d["feature_columns"]
top_50_teams  = d["top_50_teams"]
print(f"✅ Model loaded — {len(feature_cols)} features")

def build_row(data):
    t1_name = data.get("team1_name", "Other")
    t2_name = data.get("team2_name", "Other")
    if t1_name not in top_50_teams: t1_name = "Other"
    if t2_name not in top_50_teams: t2_name = "Other"

    t1_rank = float(data.get("team1_rank", 50))
    t2_rank = float(data.get("team2_rank", 50))
    rank_diff = t2_rank - t1_rank
    rank_diff_abs = abs(rank_diff)

    if rank_diff_abs <= 5:   gap_cat = "very_close"
    elif rank_diff_abs <= 20: gap_cat = "close"
    elif rank_diff_abs <= 50: gap_cat = "medium_gap"
    else:                     gap_cat = "large_gap"

    row = {col: 0 for col in feature_cols}
    row["team1_rank"]       = t1_rank
    row["team2_rank"]       = t2_rank
    row["rank_diff"]        = rank_diff
    row["rank_diff_abs"]    = rank_diff_abs
    row["team1_better_rank"]= int(rank_diff > 0)
    row["team1_Top10"]      = int(t1_rank <= 10)
    row["team2_Top10"]      = int(t2_rank <= 10)
    row["both_Top10"]       = int(t1_rank <= 10 and t2_rank <= 10)
    row["team1_started_ct"] = int(data.get("starting_ct_team", 1) == 1)

    for prefix, val in [("team1_name_", t1_name), ("team2_name_", t2_name),
                         ("map_name_", data.get("map_name","Mirage")),
                         ("rank_gap_category_", gap_cat)]:
        key = f"{prefix}{val}"
        if key in row: row[key] = 1

    return pd.DataFrame([row])[feature_cols]

@app.route("/")
def home():
    return jsonify({"status": "CS:GO Prediction API running 🎮"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        inp = build_row(data)
        scale_cols = ["team1_rank","team2_rank","rank_diff","rank_diff_abs"]
        inp[scale_cols] = scaler.transform(inp[scale_cols])
        winner = int(model.predict(inp)[0])  # 0=team2, 1=team1
        proba  = model.predict_proba(inp)[0]
        t1_prob = float(proba[1])
        t2_prob = float(proba[0])
        win_prob = max(t1_prob, t2_prob)
        conf = "High" if win_prob > 0.65 else "Moderate" if win_prob > 0.55 else "Low"
        rd = float(data.get("team2_rank",50)) - float(data.get("team1_rank",50))
        return jsonify({
            "winner": 1 if winner == 1 else 2,
            "team1_win_prob": round(t1_prob, 3),
            "team2_win_prob": round(t2_prob, 3),
            "confidence": conf,
            "rank_diff": round(rd, 1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5000)
