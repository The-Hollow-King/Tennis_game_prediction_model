import os, csv, pickle, collections, datetime
from statistics import mean
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib

# reuse logic from build_player_elo
import build_player_elo as be

DIR = be.DIR
MODEL_PATH = os.path.join(DIR, "winner_model.joblib")
META_PATH = os.path.join(DIR, "winner_model_meta.pkl")
DATASET_PATH = os.path.join(DIR, "match_training_data.csv")

SURFACES = ["Hard", "Clay", "Grass"]
START_ELO = be.START_ELO
K = be.K


def match_dt(m):
    d = str(m.get("Date", "")).strip()
    try:
        return datetime.datetime.strptime(d, "%Y%m%d")
    except Exception:
        return datetime.datetime(9999, 1, 1)


def hand_val(h):
    h = (h or "").strip().upper()
    if h == "R": return "R"
    if h == "L": return "L"
    return "U"


def build_dataset():
    meta = be.load_meta()
    rows_by = be.load_points(set(meta.keys()))
    official = pickle.load(open(be.OFFICIAL_MATCHED_PKL, "rb")) if os.path.exists(be.OFFICIAL_MATCHED_PKL) else {}

    # precompute preferred hands (same as before)
    hand_counts = collections.defaultdict(lambda: collections.Counter())
    for m in meta.values():
        p1, p2 = m.get("Player 1", "").strip(), m.get("Player 2", "").strip()
        h1, h2 = hand_val(m.get("Pl 1 hand")), hand_val(m.get("Pl 2 hand"))
        if p1: hand_counts[p1][h1] += 1
        if p2: hand_counts[p2][h2] += 1
    def pref_hand(player):
        c = hand_counts.get(player, {})
        if not c: return "U"
        order = {"R": 3, "L": 2, "U": 1}
        return sorted(c.items(), key=lambda kv: (kv[1], order.get(kv[0], 0)), reverse=True)[0][0]

    # winners
    decisions = {}
    for mid, m in meta.items():
        status, tw, detail = be.classify_and_winner(mid, m, rows_by.get(mid, []))
        om = official.get(mid)
        winner = None
        if mid in be.MANUAL:
            v = be.MANUAL[mid]
            winner = None if v == "EXCLUDE" else v
        elif status in ("complete", "complete_anomaly"):
            if mid in be.FORCE_OFFICIAL_FOR_COMPLETE and be.confident_official(om):
                winner = om["winner"]
            elif be.confident_official(om) and om["winner"] != tw:
                winner = om["winner"]
            else:
                winner = tw
        elif status == "tb_odd_position":
            if be.confident_official(om): winner = om["winner"]
            elif tw in ("1", "2"): winner = tw
        else:
            if be.confident_official(om): winner = om["winner"]
            elif om is not None and om.get("winner") in ("1", "2") and om.get("ts", 0) >= 0.55 and om.get("rdok", 0) == 1 and -5 <= om.get("gap", 999) <= 21:
                winner = om["winner"]
            elif om is not None and om.get("winner") in ("1", "2") and om.get("ts", 0) >= 0.4 and om.get("rdok", 0) == 1 and 0 <= om.get("gap", 999) <= 14:
                winner = om["winner"]
        decisions[mid] = winner

    # build pre-match features chronologically
    elo = collections.defaultdict(lambda: {s: START_ELO for s in SURFACES})
    matches_played = collections.defaultdict(lambda: {s: 0 for s in SURFACES})
    ordered = sorted(meta.values(), key=lambda m: (match_dt(m), m.get("match_id", "")))

    rows = []
    for m in ordered:
        mid = m["match_id"]
        winner = decisions.get(mid)
        p1 = m.get("Player 1", "").strip()
        p2 = m.get("Player 2", "").strip()
        surface = (m.get("Surface") or "").strip()
        if not p1 or not p2 or surface not in SURFACES or winner not in ("1", "2"):
            continue
        # pre-match features
        p1e = {s: elo[p1][s] for s in SURFACES}
        p2e = {s: elo[p2][s] for s in SURFACES}
        p1_over = mean(p1e.values())
        p2_over = mean(p2e.values())
        p1_surf = p1e[surface]
        p2_surf = p2e[surface]
        # ensure hand
        h1 = pref_hand(p1)
        h2 = pref_hand(p2)
        gender = 'M' if str(m.get('gender','')).upper() == 'M' or '-M-' in mid else ('W' if str(m.get('gender','')).upper() == 'W' or '-W-' in mid else 'U')
        bo = 5 if str(m.get("Best of", "")).strip() == "5" else 3
        row = {
            "match_id": mid,
            "date": m.get("Date", ""),
            "gender": gender,
            "surface": surface,
            "best_of": bo,
            "p1_hand": h1,
            "p2_hand": h2,
            "p1_elo_surface": p1_surf,
            "p2_elo_surface": p2_surf,
            "elo_surface_diff": p1_surf - p2_surf,
            "p1_elo_overall": p1_over,
            "p2_elo_overall": p2_over,
            "elo_overall_diff": p1_over - p2_over,
            "p1_surface_matches": matches_played[p1][surface],
            "p2_surface_matches": matches_played[p2][surface],
            "p1_total_matches": sum(matches_played[p1].values()),
            "p2_total_matches": sum(matches_played[p2].values()),
            "target_p1_wins": 1 if winner == "1" else 0,
        }
        rows.append(row)

        # update elo after match (post-match)
        e1 = 1.0 / (1.0 + 10 ** ((p2_surf - p1_surf) / 400.0))
        e2 = 1.0 - e1
        s1 = 1.0 if winner == "1" else 0.0
        s2 = 1.0 - s1
        elo[p1][surface] = p1_surf + K * (s1 - e1)
        elo[p2][surface] = p2_surf + K * (s2 - e2)
        matches_played[p1][surface] += 1
        matches_played[p2][surface] += 1

    df = pd.DataFrame(rows)
    return df, hand_counts


def train(df):
    feature_cols = [
        "p1_elo_surface", "p2_elo_surface", "elo_surface_diff",
        "p1_elo_overall", "p2_elo_overall", "elo_overall_diff",
        "p1_surface_matches", "p2_surface_matches",
        "p1_total_matches", "p2_total_matches",
        "best_of",
    ]
    cat_cols = ["surface", "gender", "p1_hand", "p2_hand"]
    X = pd.get_dummies(df[feature_cols + cat_cols], columns=cat_cols, drop_first=False)
    y = df["target_p1_wins"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, pred)
    try:
        auc = roc_auc_score(y_test, proba)
    except Exception:
        auc = None
    print(f"rows={len(df)} train={len(X_train)} test={len(X_test)}")
    print(f"accuracy={acc:.4f} auc={auc:.4f}" if auc is not None else f"accuracy={acc:.4f}")
    print("features:", list(X.columns))
    # feature importances
    imps = sorted(zip(X.columns, clf.feature_importances_), key=lambda x: -x[1])
    print("top feature importances:")
    for name, imp in imps[:15]:
        print(f"  {name}: {imp:.4f}")
    return clf, list(X.columns), {"accuracy": acc, "auc": auc, "n_rows": len(df), "features": list(X.columns)}


def main():
    df, _ = build_dataset()
    df.to_csv(DATASET_PATH, index=False)
    print(f"saved dataset {DATASET_PATH} ({len(df)} rows)")
    clf, cols, meta = train(df)
    joblib.dump(clf, MODEL_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)
    print(f"saved model {MODEL_PATH}")

if __name__ == "__main__":
    main()
