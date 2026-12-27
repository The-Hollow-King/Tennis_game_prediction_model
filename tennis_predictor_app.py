import os
import csv
import pickle
import re
import unicodedata
import datetime
import collections
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from statistics import mean

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

DIR = os.path.dirname(os.path.abspath(__file__))
ELO_CSV = os.path.join(DIR, "player_elo_ratings.csv")
MODEL_PATH = os.path.join(DIR, "winner_model.joblib")
META_PATH = os.path.join(DIR, "winner_model_meta.pkl")

SURFACES = ["Hard", "Clay", "Grass"]
DEFAULT_SURFACE = "Hard"


def _norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_players():
    players = {}
    by_norm = {}
    if not os.path.exists(ELO_CSV):
        return players, by_norm, []
    all_rows = []
    with open(ELO_CSV, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = (r.get("player") or "").strip()
            if not name:
                continue
            players[name] = r
            players[name.lower()] = r
            by_norm[_norm_name(name)] = r
            all_rows.append(name)
    return players, by_norm, all_rows


def load_gender_map():
    # infer gender from matches.csv if present
    gender = {}
    matches = os.path.join(DIR, "matches.csv")
    if os.path.exists(matches):
        with open(matches, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                g = (r.get("gender") or "").strip().upper()
                if not g:
                    mid = r.get("match_id", "")
                    g = "M" if "-M-" in mid else ("W" if "-W-" in mid else "")
                for k in ("Player 1", "Player 2"):
                    p = (r.get(k) or "").strip()
                    if p and g in ("M", "W"):
                        gender.setdefault(p, g)
    return gender


class Predictor:
    def __init__(self):
        self.players, self.players_norm, self.player_names = load_players()
        self.gender_map = load_gender_map()
        self.model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
        self.meta = pickle.load(open(META_PATH, "rb")) if os.path.exists(META_PATH) else None
        self.feature_cols = self.meta.get("features") if self.meta else None
        self.app_state = {}
        state_path = os.path.join(DIR, "app_state.pkl")
        if os.path.exists(state_path):
            try:
                self.app_state = pickle.load(open(state_path, "rb"))
            except Exception:
                self.app_state = {}
        self.elo_state = self.app_state.get("elo", {})
        self.matches_played = self.app_state.get("matches_played", {})
        self.wins = self.app_state.get("wins", {})
        self.recent = self.app_state.get("recent", {})
        self.h2h_wins = self.app_state.get("h2h_wins", {})
        self.last_date = self.app_state.get("last_date", {})

    def find_player(self, name):
        if not name:
            return None
        name = str(name).strip()
        if not name:
            return None
        if name in self.players:
            return self.players[name]
        low = name.lower()
        if low in self.players:
            return self.players[low]
        n = _norm_name(name)
        if n in self.players_norm:
            return self.players_norm[n]
        # try contains / token overlap for common name variants
        candidates = []
        for cand_name in self.player_names:
            cn = _norm_name(cand_name)
            if not cn:
                continue
            if n == cn or n in cn or cn in n:
                candidates.append(cand_name)
        if len(candidates) == 1:
            return self.players.get(candidates[0])
        # token overlap
        nt = set(n.split())
        if nt:
            scored = []
            for cand_name in self.player_names:
                ct = set(_norm_name(cand_name).split())
                if not ct:
                    continue
                overlap = len(nt & ct) / max(len(nt), len(ct))
                if overlap >= 0.8:
                    scored.append((overlap, cand_name))
            scored.sort(reverse=True)
            if scored and (len(scored) == 1 or scored[0][0] > scored[1][0] + 0.05):
                return self.players.get(scored[0][1])
        return None

    def suggest_players(self, name, limit=5):
        n = _norm_name(name)
        nt = set(n.split())
        scored = []
        for cand in self.player_names:
            cn = _norm_name(cand)
            ct = set(cn.split())
            score = 0.0
            if n and (n in cn or cn in n):
                score = 0.9
            if nt and ct:
                score = max(score, len(nt & ct) / max(len(nt), len(ct)))
            if score > 0:
                scored.append((score, cand))
        scored.sort(reverse=True)
        return [c for _, c in scored[:limit]]

    def player_features(self, p_row, surface):
        # p_row is dict from elo csv
        def fnum(k, default=1500.0):
            try:
                return float(p_row.get(k, default))
            except Exception:
                return default
        elo_hard = fnum("elo_hard")
        elo_clay = fnum("elo_clay")
        elo_grass = fnum("elo_grass")
        surf_map = {"Hard": elo_hard, "Clay": elo_clay, "Grass": elo_grass}
        elo_surface = surf_map.get(surface, fnum("elo_overall"))
        elo_overall = fnum("elo_overall")
        return {
            "elo_surface": elo_surface,
            "elo_overall": elo_overall,
            "elo_hard": elo_hard,
            "elo_clay": elo_clay,
            "elo_grass": elo_grass,
            "matches_hard": fnum("matches_hard", 0),
            "matches_clay": fnum("matches_clay", 0),
            "matches_grass": fnum("matches_grass", 0),
            "matches_total": fnum("matches_total", 0),
            "hand": (p_row.get("preferred_hand") or "U").strip().upper(),
        }

    def _stat_pack(self, player_name, surface):
        ms = self.matches_played.get(player_name, {})
        ws = self.wins.get(player_name, {})
        total_mp = sum(ms.values()) if ms else 0
        total_w = sum(ws.values()) if ws else 0
        surf_mp = int(ms.get(surface, 0)) if ms else 0
        surf_w = int(ws.get(surface, 0)) if ws else 0
        overall_wr = (total_w / total_mp) if total_mp > 0 else 0.5
        surf_wr = (surf_w / surf_mp) if surf_mp > 0 else 0.5
        rec = self.recent.get(player_name, [])
        recent_form = (sum(rec[-10:]) / len(rec[-10:])) if rec else 0.5
        last = self.last_date.get(player_name)
        days = 999
        if last:
            try:
                ld = datetime.datetime.strptime(str(last), "%Y%m%d")
                days = max(0, min((datetime.datetime.now() - ld).days, 3650))
            except Exception:
                days = 999
        return {"total_matches": total_mp, "surface_matches": surf_mp, "overall_wr": overall_wr, "surface_wr": surf_wr, "recent_form": recent_form, "days_since_last": days}

    def _h2h(self, p1, p2):
        key = tuple(sorted([p1, p2]))
        p1w = int(self.h2h_wins.get(f"{key[0]}|||{key[1]}|||{p1}", 0))
        p2w = int(self.h2h_wins.get(f"{key[0]}|||{key[1]}|||{p2}", 0))
        return p1w, p2w

    def predict_match(self, p1_name, p2_name, surface=DEFAULT_SURFACE, gender="", best_of=3, sample=False):
        p1 = self.find_player(p1_name)
        p2 = self.find_player(p2_name)
        if p1 is None or p2 is None:
            missing = []
            if p1 is None: missing.append(p1_name)
            if p2 is None: missing.append(p2_name)
            msg = f"Player not found: {', '.join(missing)}"
            hints = []
            for m in missing:
                sugg = self.suggest_players(m)
                if sugg:
                    hints.append(f"{m} -> did you mean: {', '.join(sugg[:3])}?")
            if hints:
                msg += " | " + " ; ".join(hints)
            return {"error": msg}
        if surface not in SURFACES:
            surface = DEFAULT_SURFACE
        f1 = self.player_features(p1, surface)
        f2 = self.player_features(p2, surface)
        g = (gender or self.gender_map.get(p1["player"]) or self.gender_map.get(p2["player"]) or "M").upper()
        s1 = self._stat_pack(p1["player"], surface)
        s2 = self._stat_pack(p2["player"], surface)
        p1_h2h, p2_h2h = self._h2h(p1["player"], p2["player"])

        row = {
            "p1_elo_surface": f1["elo_surface"],
            "p2_elo_surface": f2["elo_surface"],
            "elo_surface_diff": f1["elo_surface"] - f2["elo_surface"],
            "p1_elo_overall": f1["elo_overall"],
            "p2_elo_overall": f2["elo_overall"],
            "elo_overall_diff": f1["elo_overall"] - f2["elo_overall"],
            "p1_surface_matches": s1["surface_matches"],
            "p2_surface_matches": s2["surface_matches"],
            "p1_total_matches": s1["total_matches"],
            "p2_total_matches": s2["total_matches"],
            "p1_winrate_surface": s1["surface_wr"],
            "p2_winrate_surface": s2["surface_wr"],
            "winrate_surface_diff": s1["surface_wr"] - s2["surface_wr"],
            "p1_winrate_overall": s1["overall_wr"],
            "p2_winrate_overall": s2["overall_wr"],
            "winrate_overall_diff": s1["overall_wr"] - s2["overall_wr"],
            "p1_recent_form_10": s1["recent_form"],
            "p2_recent_form_10": s2["recent_form"],
            "recent_form_diff": s1["recent_form"] - s2["recent_form"],
            "p1_h2h_wins": p1_h2h,
            "p2_h2h_wins": p2_h2h,
            "h2h_diff": p1_h2h - p2_h2h,
            "h2h_total": p1_h2h + p2_h2h,
            "p1_days_since_last": s1["days_since_last"],
            "p2_days_since_last": s2["days_since_last"],
            "days_since_last_diff": s1["days_since_last"] - s2["days_since_last"],
            "best_of": int(best_of) if str(best_of).strip() in ("3", "5") else 3,
            "surface": surface,
            "gender": g if g in ("M", "W") else "M",
            "p1_hand": f1["hand"] if f1["hand"] in ("R", "L") else "R",
            "p2_hand": f2["hand"] if f2["hand"] in ("R", "L") else "R",
        }
        if self.model is None or not self.feature_cols:
            diff = row["elo_surface_diff"]
            p1_win = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        else:
            X = pd.DataFrame([row])
            X = pd.get_dummies(X)
            for c in self.feature_cols:
                if c not in X.columns:
                    X[c] = 0
            X = X[self.feature_cols]
            p1_win = float(self.model.predict_proba(X)[0][1])

        # Deterministic mode picks the higher-probability player.
        # Simulation mode samples by probability so each rerun can produce a different outcome.
        if sample:
            winner = p1["player"] if random.random() < p1_win else p2["player"]
        else:
            winner = p1["player"] if p1_win >= 0.5 else p2["player"]
        return {
            "player1": p1["player"],
            "player2": p2["player"],
            "surface": surface,
            "gender": g,
            "best_of": row["best_of"],
            "p1_win_prob": p1_win,
            "p2_win_prob": 1 - p1_win,
            "winner": winner,
            "sampled": sample,
        }

class App:
    def __init__(self, root):
        self.root = root
        root.title("Tennis Match Winner Predictor")
        self.predictor = Predictor()
        self.last_results = []
        self.last_csv_path = None
        self.last_csv_mode = None  # 'matches' or 'players'
        self.run_count = 0
        self.session_log = []
        self._build_ui()

    def _build_ui(self):
        frm = ttk.Frame(self.root, padding=8)
        frm.pack(fill=tk.BOTH, expand=True)

        # menu for session log
        menubar = tk.Menu(self.root)
        log_menu = tk.Menu(menubar, tearoff=0)
        log_menu.add_command(label="View previous predictions / runs", command=self.show_log_window)
        log_menu.add_command(label="Clear session log", command=self.clear_session_log)
        menubar.add_cascade(label="Log", menu=log_menu)
        self.root.config(menu=menubar)

        info = ttk.Label(frm, text=f"Loaded {len(self.predictor.player_names)} players from player_elo_ratings.csv")
        info.pack(anchor="w")

        # manual input
        manual = ttk.LabelFrame(frm, text="Manual match prediction", padding=8)
        manual.pack(fill=tk.X)
        ttk.Label(manual, text="Player 1").grid(row=0, column=0, sticky="w")
        ttk.Label(manual, text="Player 2").grid(row=0, column=2, sticky="w")
        ttk.Label(manual, text="Surface").grid(row=0, column=4, sticky="w")
        ttk.Label(manual, text="Gender").grid(row=0, column=6, sticky="w")
        ttk.Label(manual, text="Best of").grid(row=0, column=8, sticky="w")

        self.p1_var = tk.StringVar()
        self.p2_var = tk.StringVar()
        self.surface_var = tk.StringVar(value="Hard")
        self.gender_var = tk.StringVar(value="M")
        self.bo_var = tk.StringVar(value="3")
        self.sample_var = tk.BooleanVar(value=True)

        ttk.Entry(manual, textvariable=self.p1_var, width=28).grid(row=0, column=1, padx=4)
        ttk.Entry(manual, textvariable=self.p2_var, width=28).grid(row=0, column=3, padx=4)
        ttk.Combobox(manual, textvariable=self.surface_var, values=SURFACES, width=8, state="readonly").grid(row=0, column=5, padx=4)
        ttk.Combobox(manual, textvariable=self.gender_var, values=["M", "W"], width=4, state="readonly").grid(row=0, column=7, padx=4)
        ttk.Combobox(manual, textvariable=self.bo_var, values=["3", "5"], width=4, state="readonly").grid(row=0, column=9, padx=4)
        ttk.Button(manual, text="Predict match", command=self.predict_manual).grid(row=0, column=10, padx=6)
        ttk.Button(manual, text="Search player", command=self.search_player).grid(row=0, column=11, padx=4)

        # file input
        filefrm = ttk.LabelFrame(frm, text="Tournament / CSV input", padding=8)
        filefrm.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(filefrm, text="Load match CSV and predict", command=self.load_csv).pack(side=tk.LEFT)
        ttk.Button(filefrm, text="Simulate bracket from player list CSV", command=self.load_player_list).pack(side=tk.LEFT, padx=6)
        ttk.Button(filefrm, text="Re-run loaded CSV", command=self.rerun_csv).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(filefrm, text="Probabilistic simulation (outcome can vary each run)", variable=self.sample_var).pack(side=tk.LEFT, padx=10)
        ttk.Label(filefrm, text="Match CSV: round,player1,player2[,surface,gender,best_of]. Player list CSV: player[,surface,gender,best_of]").pack(side=tk.LEFT, padx=10)

        # output
        outfrm = ttk.Frame(frm)
        outfrm.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        left = ttk.LabelFrame(outfrm, text="Results", padding=6)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text = tk.Text(left, width=70, height=22)
        self.text.pack(fill=tk.BOTH, expand=True)

        right = ttk.LabelFrame(outfrm, text="Bracket diagram", padding=6)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = plt.Figure(figsize=(7, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.axis('off')
        self.ax.set_title('Bracket will appear here')
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def log(self, msg, also_session=True):
        self.text.insert(tk.END, msg + "\n")
        self.text.see(tk.END)
        if also_session:
            self.session_log.append(msg)

    def clear(self):
        self.text.delete("1.0", tk.END)

    def _start_run(self, label):
        self.run_count += 1
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        header = f"=== Run {self.run_count} | {ts} | {label} ==="
        self.log(header)
        return header

    def rerun_csv(self):
        if not self.last_csv_path or not self.last_csv_mode:
            messagebox.showinfo("No CSV", "Load a CSV first, then you can re-run it.")
            return
        if self.last_csv_mode == 'matches':
            self._run_match_csv(self.last_csv_path, rerun=True)
        elif self.last_csv_mode == 'players':
            self._run_player_list_csv(self.last_csv_path, rerun=True)

    def show_log_window(self):
        win = tk.Toplevel(self.root)
        win.title("Previous predictions / run log")
        win.geometry("900x500")
        frm = ttk.Frame(win, padding=8)
        frm.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frm, text="Session log (all runs and predictions in this app session):").pack(anchor="w")
        txt = tk.Text(frm, wrap="none")
        txt.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        yscroll = ttk.Scrollbar(txt, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=yscroll.set)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        content = "\n".join(self.session_log) if self.session_log else "(No predictions yet.)"
        txt.insert("1.0", content)
        txt.configure(state="disabled")

    def clear_session_log(self):
        if not self.session_log:
            return
        if messagebox.askyesno("Clear log", "Clear the in-app session prediction log?"):
            self.session_log.clear()
            self.log("(Session log cleared)", also_session=False)

    def search_player(self):
        q = self.p1_var.get().strip() or self.p2_var.get().strip()
        if not q:
            messagebox.showinfo("Search", "Type a name in Player 1 or Player 2, then click Search player.")
            return
        matches = self.predictor.suggest_players(q, limit=15)
        self.clear()
        self.log(f"Search: {q}")
        if not matches:
            self.log("No close matches found in player_elo_ratings.csv.")
            self.log(f"Total players available: {len(self.predictor.player_names)}")
        else:
            self.log("Closest players in Elo database:")
            for m in matches:
                self.log(f" - {m}")
        self.log("")
        self.log("Note: player list comes from the Match Charting Project (MCP) data in this folder (volunteer-charted matches), not a full ATP/WTA database.")

    def predict_manual(self):
        p1 = self.p1_var.get().strip()
        p2 = self.p2_var.get().strip()
        if not p1 or not p2:
            messagebox.showwarning("Missing input", "Enter both player names.")
            return
        # always recompute fresh on every click
        surface = self.surface_var.get()
        gender = self.gender_var.get()
        bo = self.bo_var.get()
        sample = bool(self.sample_var.get())
        res = self.predictor.predict_match(p1, p2, surface, gender, bo, sample=sample)
        if "error" in res:
            self.log(res["error"])
            self.draw_bracket([])
            return
        self.last_results = [{"round": "Match", **res}]
        mode = "probabilistic" if sample else "deterministic"
        self._start_run(f"Manual prediction ({mode}): {res['player1']} vs {res['player2']}")
        self.log(self._format_result(res))
        self.draw_bracket(self.last_results)
        self.canvas.draw_idle()

    def _format_result(self, res):
        return (f"{res.get('round','Match')}: {res['player1']} vs {res['player2']} ({res['surface']}, BO{res.get('best_of',3)}) -> "
                f"Winner: {res['winner']} | P({res['player1']})={res['p1_win_prob']:.1%}, P({res['player2']})={res['p2_win_prob']:.1%}")

    def _get_field(self, row, *keys):
        for k in keys:
            if k in row and str(row[k]).strip():
                return str(row[k]).strip()
            for rk in row.keys():
                if rk.strip().lower() == k.lower() and str(row[rk]).strip():
                    return str(row[rk]).strip()
        return ""

    def load_csv(self):
        path = filedialog.askopenfilename(title="Select tournament CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        self.last_csv_path = path
        self.last_csv_mode = 'matches'
        self._run_match_csv(path, rerun=False)

    def _run_match_csv(self, path, rerun=False):
        try:
            rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
        except Exception as e:
            messagebox.showerror("Error", f"Could not read CSV: {e}")
            return
        if not rows:
            messagebox.showwarning("Empty", "CSV has no rows.")
            return
        if self.session_log:
            self.log("")  # separator between runs
        sample = bool(self.sample_var.get())
        mode = "probabilistic" if sample else "deterministic"
        label = f"{'Re-run' if rerun else 'Run'} match CSV ({mode}): {os.path.basename(path)}"
        self._start_run(label)
        self.log(f"File: {path}")
        results = []
        for i, row in enumerate(rows, 1):
            p1 = self._get_field(row, "player1", "player_1", "p1", "Player 1")
            p2 = self._get_field(row, "player2", "player_2", "p2", "Player 2")
            rnd = self._get_field(row, "round", "Round") or f"Match {i}"
            surface = self._get_field(row, "surface", "Surface") or self.surface_var.get()
            gender = self._get_field(row, "gender", "Gender") or self.gender_var.get()
            bo = self._get_field(row, "best_of", "Best of", "bo") or self.bo_var.get()
            if not p1 or not p2:
                self.log(f"{rnd}: skipped (missing player names)")
                continue
            res = self.predictor.predict_match(p1, p2, surface, gender, bo, sample=sample)
            if "error" in res:
                self.log(f"{rnd}: {res['error']}")
                continue
            res["round"] = rnd
            results.append(res)
            self.log(self._format_result(res))

        self.last_results = results
        if results:
            self.draw_bracket(results)
            self.log("")
            self.log(f"Total matches predicted: {len(results)}")
        else:
            self.log("No valid matches predicted.")

    def load_player_list(self):
        path = filedialog.askopenfilename(title="Select player list CSV (column: player)", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        self.last_csv_path = path
        self.last_csv_mode = 'players'
        self._run_player_list_csv(path, rerun=False)

    def _run_player_list_csv(self, path, rerun=False):
        try:
            rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
        except Exception as e:
            messagebox.showerror("Error", f"Could not read CSV: {e}")
            return
        players = []
        surface = self.surface_var.get()
        gender = self.gender_var.get()
        bo = self.bo_var.get()
        for row in rows:
            name = self._get_field(row, "player", "name", "Player", "Name")
            if name:
                players.append(name)
                surface = self._get_field(row, "surface", "Surface") or surface
                gender = self._get_field(row, "gender", "Gender") or gender
                bo = self._get_field(row, "best_of", "Best of", "bo") or bo
        if len(players) < 2:
            messagebox.showwarning("Need players", "Provide at least 2 players in a 'player' column.")
            return
        # pad to power of two with byes
        n = 1
        while n < len(players):
            n *= 2
        byes = n - len(players)
        bracket_players = players + ["BYE"] * byes
        round_names = {2: "F", 4: "SF", 8: "QF", 16: "R16", 32: "R32", 64: "R64", 128: "R128"}
        if self.session_log:
            self.log("")
        sample = bool(self.sample_var.get())
        mode = "probabilistic" if sample else "deterministic"
        label = f"{'Re-run' if rerun else 'Run'} bracket simulation ({mode}): {os.path.basename(path)}"
        self._start_run(label)
        self.log(f"File: {path}")
        self.log(f"Simulating {n}-player bracket ({len(players)} players, {byes} byes)")
        results = []
        current = bracket_players
        round_size = n
        while round_size >= 2:
            rnd = round_names.get(round_size, f"R{round_size}")
            next_round = []
            for i in range(0, len(current), 2):
                p1, p2 = current[i], current[i+1]
                if p1 == "BYE" and p2 == "BYE":
                    next_round.append("BYE")
                    continue
                if p2 == "BYE":
                    self.log(f"{rnd}: {p1} advances (bye)")
                    next_round.append(p1)
                    continue
                if p1 == "BYE":
                    self.log(f"{rnd}: {p2} advances (bye)")
                    next_round.append(p2)
                    continue
                res = self.predictor.predict_match(p1, p2, surface, gender, bo, sample=sample)
                if "error" in res:
                    self.log(f"{rnd}: {res['error']}")
                    # fall back to first player
                    next_round.append(p1)
                    continue
                res["round"] = rnd
                results.append(res)
                self.log(self._format_result(res))
                next_round.append(res["winner"])
            current = next_round
            round_size = round_size // 2
            if len(current) == 1:
                self.log("")
                self.log(f"Champion: {current[0]}")
                break
        self.last_results = results
        if results:
            self.draw_bracket(results)
        self.log(f"Total matches predicted: {len(results)}")

    def draw_bracket(self, results):
        self.ax.clear()
        self.ax.axis('off')
        if not results:
            self.ax.set_title('No results')
            self.canvas.draw()
            return

        # group by round
        round_order = ["R128","R64","R32","R16","QF","SF","F","Final","Match"]
        def round_key(r):
            r = str(r).strip()
            ru = r.upper()
            for idx, name in enumerate(round_order):
                if ru == name.upper():
                    return idx
            # try to parse R<number>
            if ru.startswith('R') and ru[1:].isdigit():
                return 10 - int(ru[1:]) / 1000.0
            return 50
        groups = {}
        for r in results:
            groups.setdefault(r.get('round','Match'), []).append(r)
        ordered_rounds = sorted(groups.keys(), key=round_key)

        # if it looks like a real bracket, draw bracket; else draw list by rounds
        # Simple bracket drawing: columns = rounds, matches stacked
        ncols = len(ordered_rounds)
        max_matches = max(len(groups[r]) for r in ordered_rounds)
        if ncols == 1 and len(results) == 1:
            # single match
            r = results[0]
            self.ax.text(0.5, 0.6, f"{r['player1']}", ha='center', va='center', fontsize=11,
                         bbox=dict(boxstyle='round', facecolor='#dff0ff' if r['winner']==r['player1'] else 'white'))
            self.ax.text(0.5, 0.4, f"{r['player2']}", ha='center', va='center', fontsize=11,
                         bbox=dict(boxstyle='round', facecolor='#dff0ff' if r['winner']==r['player2'] else 'white'))
            self.ax.text(0.5, 0.5, f"Winner: {r['winner']} ({max(r['p1_win_prob'],r['p2_win_prob']):.0%})", ha='center', va='center', fontsize=10, color='darkgreen')
            self.ax.set_xlim(0,1); self.ax.set_ylim(0,1)
            self.canvas.draw()
            return

        x_positions = np.linspace(0.05, 0.95, ncols) if ncols > 1 else [0.5]
        for col, rnd in enumerate(ordered_rounds):
            matches = groups[rnd]
            mcount = len(matches)
            ys = np.linspace(0.9, 0.1, mcount) if mcount > 1 else [0.5]
            self.ax.text(x_positions[col], 0.97, str(rnd), ha='center', va='top', fontsize=10, fontweight='bold')
            for i, m in enumerate(matches):
                y = ys[i]
                # box for match
                label = f"{m['player1']}\nvs\n{m['player2']}\n=> {m['winner']}\n({max(m['p1_win_prob'],m['p2_win_prob']):.0%})"
                self.ax.text(x_positions[col], y, label, ha='center', va='center', fontsize=7,
                             bbox=dict(boxstyle='round,pad=0.3', facecolor='#eef7ee', edgecolor='gray'))
                # draw connector to next round
                if col < ncols - 1:
                    next_x = x_positions[col+1]
                    self.ax.plot([x_positions[col]+0.06, next_x-0.06], [y, y], color='gray', linewidth=0.5, alpha=0.4)
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.set_title('Tournament bracket / match predictions', fontsize=11)
        self.fig.tight_layout()
        self.canvas.draw()


def main():
    root = tk.Tk()
    root.geometry("1400x800")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
