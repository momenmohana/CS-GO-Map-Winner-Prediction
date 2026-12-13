"""
Run this once to train and save the model.
Place in the same folder as: data/dataset.csv
"""
import pickle, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv("data/dataset.csv")

# ── Cleaning ──
df = df.dropna(subset=["map_name"])
df = df[df["map_name"] != "Default"]
df["map_name"] = df["map_name"].str.strip().str.title()
df = df.dropna(subset=["starting_ct_team"])
df["starting_ct_team"] = df["starting_ct_team"].astype(int)
df["team1_rank"] = df["team1_rank"].fillna(df["team1_rank"].median())
df["team2_rank"] = df["team2_rank"].fillna(df["team2_rank"].median())

# ── Feature engineering ──
df["rank_diff"]     = df["team2_rank"] - df["team1_rank"]
df["rank_diff_abs"] = df["rank_diff"].abs()
df["team1_better_rank"] = (df["rank_diff"] > 0).astype(int)
df["team1_Top10"]   = (df["team1_rank"] <= 10).astype(int)
df["team2_Top10"]   = (df["team2_rank"] <= 10).astype(int)
df["both_Top10"]    = ((df["team1_rank"] <= 10) & (df["team2_rank"] <= 10)).astype(int)
df["rank_gap_category"] = pd.cut(df["rank_diff_abs"], bins=[0,5,20,50,float("inf")],
    labels=["very_close","close","medium_gap","large_gap"], include_lowest=True)

# ── Drop leakage cols ──
df = df.drop(columns=["team1_rounds","team2_rounds","winner","team1_ct_rounds",
    "team2_t_rounds","team1_t_rounds","team2_ct_rounds","event_id",
    "team1_map_wins_raw","team2_map_wins_raw","match_date","match_id"], errors="ignore")

# ── Team grouping ──
all_teams = pd.concat([df["team1_name"], df["team2_name"]])
top_50 = all_teams.value_counts().head(50).index.tolist()
df["team1_name"] = df["team1_name"].apply(lambda t: t if t in top_50 else "Other")
df["team2_name"] = df["team2_name"].apply(lambda t: t if t in top_50 else "Other")

# ── Encoding ──
cat_cols = ["team1_name","team2_name","map_name","rank_gap_category"]
df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=int)
df_enc["team1_win"] = (df_enc["map_winner_team"] == 1).astype(int)
df_enc["team1_started_ct"] = (df_enc["starting_ct_team"] == 1).astype(int)
df_enc = df_enc.drop(columns=["map_winner_team","starting_ct_team"])

X = df_enc.drop("team1_win", axis=1)
y = df_enc["team1_win"]
feature_cols = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scale_cols = ["team1_rank","team2_rank","rank_diff","rank_diff_abs"]
X_train = X_train.copy(); X_test = X_test.copy()
scaler = StandardScaler()
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test[scale_cols]  = scaler.transform(X_test[scale_cols])

print("Training Tuned Random Forest...")
model = RandomForestClassifier(
    n_estimators=200, max_depth=10, min_samples_split=2,
    min_samples_leaf=1, max_features="sqrt", class_weight=None,
    random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print(f"Accuracy : {accuracy_score(y_test,y_pred):.4f}")
print(f"Macro F1 : {f1_score(y_test,y_pred,average='macro'):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test,y_prob):.4f}")

with open("csgo_model.pkl","wb") as f:
    pickle.dump({"model":model,"scaler":scaler,
                 "feature_columns":feature_cols,"top_50_teams":top_50}, f)
print(f"\n✅ Saved → csgo_model.pkl  ({len(feature_cols)} features)")
