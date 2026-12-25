import csv
import glob
import os
import pickle
import re
import unicodedata
import datetime
import collections
from statistics import mean

DIR = os.path.dirname(os.path.abspath(__file__))
MATCH_FILES = ["charting-m-matches.csv", "charting-w-matches.csv"]
POINT_GLOB = "charting-*-points-*.csv"
OFFICIAL_MATCHED_PKL = os.path.join(DIR, "official_matched4.pkl")
OUT_CSV = os.path.join(DIR, "player_elo_ratings.csv")
REPORT = os.path.join(DIR, "elo_build_report.txt")

START_ELO = 1500.0
K = 32.0
SURFACES = ["Hard", "Clay", "Grass"]

# Manual winner resolutions for non-complete matches with no reliable official match.
# value: "1" or "2" (Player 1 / Player 2 wins) or "EXCLUDE"
MANUAL = {
    # TB odd-position exhibitions / non-tour events with no official row in Sackmann mirror.
    "20011214-M-St_Anton_EXH-RR-Roger_Federer-Markus_Hipfl": "1",  # TB 10-7 in points => P1 Federer won match TB.
    "20211208-M-French_Club-RR-Benjamin_Bonzi-Lucas_Pouille": "1",  # TB 10-4 in points => P1 Bonzi won match TB.
    # Official exists but name-key matching missed (surname mismatch: Artunedo vs Artunedo Martinavarro).
    "20120806-M-Finland_F1-SF-Andres_Artunedo-Vladimir_Ivanov": "2",  # Vladimir Ivanov def. A. Artunedo Martinavarro 6-0 1-1 RET (Sackmann).
    # Unresolvable / no reliable winner.
    "20120106-M-Doha_EXH-RR-Jo_Wilfried_Tsonga-Stefan_Edberg": "EXCLUDE",  # partial, exhibition, no result.
    "20240121-M-Punta_del_Este_CH-R32-Alvaro_Guillen_Meza-Tomas_Barrios_Vera": "EXCLUDE",  # TB unfinished 5-5, no official.
    "20251214-W-Dutch_Championships-F-Sarah_Van_Emst-Britt_Du_Pree": "EXCLUDE",  # no official result found.
    # Future/placeholder 2026 matches not in official archive at build time.
    "20260705-M-Wimbledon-R16-Hubert_Hurkacz-Jan_Lennard_Struff": "EXCLUDE",
    "20260727-M-Washington-R32-Lorenzo_Musetti-Matteo_Arnaldi": "EXCLUDE",
    "20261001-W-Beijing-R128-Xinran_Sun-Eva_Lys": "EXCLUDE",
    "20261003-W-Beijing-R64-Qinwen_Zheng-Anna_Kalinskaya": "EXCLUDE",
    "20261005-M-Beijing-SF-Hubert_Hurkacz-Alex_De_Minaur": "EXCLUDE",
    "20261006-M-Beijing-F-Novak_Djokovic-Alex_De_Minaur": "EXCLUDE",
    "20261024-M-Almaty-SF-Daniil_Medvedev-Alexander_Bublik": "EXCLUDE",
}

# Complete-match tally disagreements where official same-event match is trusted over point tally.
# (These are rare MCP point-chart encoding/tally anomalies; verified against Sackmann same-event records.)
FORCE_OFFICIAL_FOR_COMPLETE = {
    "19940605-W-Roland_Garros-F-Mary_Pierce-Arantxa_Sanchez_Vicario",
    "20020203-M-Milan-F-Roger_Federer-Davide_Sanguinetti",
    "20040731-M-Canada_Masters-SF-Nicolas_Kiefer-Andy_Roddick",
    "20260311-W-Indian_Wells-R16-Iga_Swiatek-Karolina_Muchova",
}
# Explicitly DO NOT trust official for these (bad official match mapping / non-tour exhibition mismatch):
# 20030904-W-Filderstadt-F-Kim_Clijsters-Justine_Henin  (official matched US Open by mistake)
# 20241020-M-Six_Kings_Slam-F-Jannik_Sinner-Carlos_Alcaraz (official matched Beijing by mistake)

REG_TOKENS = {"0", "15", "30", "40", "AD"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def surname(s):
    t = norm(s).split()
    return t[-1] if t else ""


def reg_game_winner(group, noad=False):
    a = b = 0
    for i, row in enumerate(group):
        w = row["PtWinner"]
        if w == "1":
            a += 1
        elif w == "2":
            b += 1
        else:
            return None, "badptw"
        won = (a >= 4 and a - b >= 2) or (noad and a >= 4 and a - b == 1)
        lost = (b >= 4 and b - a >= 2) or (noad and b >= 4 and b - a == 1)
        if won:
            return ("1" if i == len(group) - 1 else None), ("early_end" if i != len(group) - 1 else None)
        if lost:
            return ("2" if i == len(group) - 1 else None), ("early_end" if i != len(group) - 1 else None)
    return None, None


def classify_and_winner(mid, m, rows):
    # returns (status, winner_or_None, detail)
    if not rows:
        return "nopoints", None, "no point rows"
    rows = sorted(rows, key=lambda r: int(r["Pt"]))
    last = rows[-1]
    gid = last["Gm#"]
    i = len(rows) - 1
    while i > 0 and rows[i - 1]["Gm#"] == gid:
        i -= 1
    group = rows[i:]
    tokens = set()
    for r in group:
        tokens.update(r["Pts"].split("-"))
    is_reg = tokens.issubset(REG_TOKENS) and (bool(tokens & (REG_TOKENS - {"0"})) or len(tokens) <= 1)
    c1 = sum(1 for r in group if r["PtWinner"] == "1")
    c2 = sum(1 for r in group if r["PtWinner"] == "2")
    s1, s2, g1, g2 = int(last["Set1"]), int(last["Set2"]), int(last["Gm1"]), int(last["Gm2"])
    tour = m.get("Tournament") or ""
    gender = "M" if "-M-" in mid else "W"
    bo = str(m.get("Best of", "")).strip()
    is_ng = tour.startswith("NextGen")
    noad = is_ng

    if is_reg:
        gw, err = reg_game_winner(group, noad=noad)
        if gw is None:
            return "incomplete_game", None, f"REG unfinished c={c1}-{c2} err={err}"
        gg1 = g1 + (gw == "1")
        gg2 = g2 + (gw == "2")
        need = 4 if is_ng else 6
        if not (max(gg1, gg2) >= need and abs(gg1 - gg2) >= 2):
            return "incomplete_set_game_finished", None, f"game {gw} -> games {gg1}-{gg2}"
        setw = gw
    else:
        setw = "1" if c1 > c2 else ("2" if c2 > c1 else None)
        hi, lo = max(c1, c2), min(c1, c2)
        tb_ok = hi >= 7 and hi - lo >= 2
        need_tb_games = 3 if is_ng else 6
        tb_pos_ok = (g1 == need_tb_games and g2 == need_tb_games)
        if setw is None or not tb_ok:
            return "incomplete_game", None, f"TB unfinished c={c1}-{c2}"
        if not tb_pos_ok:
            # match tiebreak / deciding TB (e.g. Laver Cup, final-set TB, old 9-point TB)
            # winner of tiebreak is match winner in these cases.
            return "tb_odd_position", setw, f"TB {c1}-{c2} at g={g1}-{g2} s={s1}-{s2}"
        setw = setw

    ws = s1 + (setw == "1")
    ls = s2 + (setw == "2")
    if gender == "W":
        target = 2
    elif bo == "5":
        target = 3
    else:
        target = 3 if max(ws, ls) >= 3 else 2
    if is_ng:
        target = 3
    if max(ws, ls) >= target and min(ws, ls) < target:
        winner = "1" if ws > ls else "2"
        return "complete", winner, f"tally {ws}-{ls} target {target}"
    if ws >= target and ls >= target:
        winner = "1" if ws > ls else "2"
        return "complete_anomaly", winner, f"BOTH {ws}-{ls} target {target}"
    return "partial", None, f"setw {setw} -> tally {ws}-{ls} target {target}"


def load_meta():
    meta = {}
    for fn in MATCH_FILES:
        path = os.path.join(DIR, fn)
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                meta[r["match_id"]] = r
    return meta


def load_points(meta_ids):
    rows_by = collections.defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(DIR, POINT_GLOB))):
        with open(fn, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                mid = r.get("match_id")
                if mid in meta_ids:
                    rows_by[mid].append(r)
    return rows_by


def confident_official(om):
    # same-event confidence: decent name/tournament alignment and plausible date gap.
    if om is None or om.get("winner") not in ("1", "2"):
        return False
    ts = om.get("ts", 0)
    gap = om.get("gap", 999)
    rdok = om.get("rdok", 0)
    # strong name/tournament match allows small round/date quirks
    if ts >= 0.9 and -5 <= gap <= 21:
        return True
    # otherwise require round match and tighter date window
    return ts >= 0.7 and rdok == 1 and 0 <= gap <= 14


def main():
    meta = load_meta()
    rows_by = load_points(set(meta.keys()))
    official = pickle.load(open(OFFICIAL_MATCHED_PKL, "rb")) if os.path.exists(OFFICIAL_MATCHED_PKL) else {}

    # preferred hand per player (mode; tie-break R>L>U)
    hand_counts = collections.defaultdict(lambda: collections.Counter())
    for m in meta.values():
        p1, p2 = m.get("Player 1", "").strip(), m.get("Player 2", "").strip()
        h1, h2 = (m.get("Pl 1 hand") or "").strip().upper(), (m.get("Pl 2 hand") or "").strip().upper()
        if p1 and h1 in ("R", "L", "U"):
            hand_counts[p1][h1] += 1
        if p2 and h2 in ("R", "L", "U"):
            hand_counts[p2][h2] += 1

    def pref_hand(player):
        c = hand_counts.get(player, {})
        if not c:
            return "U"
        # prefer known R/L over U when counts tie in a dumb way; pick most common.
        order = {"R": 3, "L": 2, "U": 1}
        return sorted(c.items(), key=lambda kv: (kv[1], order.get(kv[0], 0)), reverse=True)[0][0]

    players = set()
    for m in meta.values():
        players.add(m.get("Player 1", "").strip())
        players.add(m.get("Player 2", "").strip())
    players.discard("")

    # determine winner per match
    decisions = {}  # mid -> dict
    stats = collections.Counter()

    for mid, m in meta.items():
        status, tw, detail = classify_and_winner(mid, m, rows_by.get(mid, []))
        om = official.get(mid)
        winner = None
        source = None
        used_status = status

        if mid in MANUAL:
            v = MANUAL[mid]
            if v == "EXCLUDE":
                winner, source = None, "manual_exclude"
            else:
                winner, source = v, "manual_override"
        elif status in ("complete", "complete_anomaly"):
            if mid in FORCE_OFFICIAL_FOR_COMPLETE and confident_official(om):
                winner, source = om["winner"], "official_override_complete_disagreement"
            elif confident_official(om) and om["winner"] != tw:
                # same-event official disagrees; trust official
                winner, source = om["winner"], "official_override_complete_disagreement"
            else:
                winner, source = tw, "point_tally"
        elif status == "tb_odd_position":
            # TB winner is match winner for Laver Cup / match-TB / deciding-TB cases.
            if confident_official(om):
                winner, source = om["winner"], "official_tb_odd_position"
            elif tw in ("1", "2"):
                winner, source = tw, "tb_points"
            else:
                winner, source = None, "tb_unresolved"
        else:
            # non-complete (partial/incomplete/nopoints)
            if confident_official(om):
                winner, source = om["winner"], f"official_{status}"
            elif om is not None and om.get("winner") in ("1", "2") and om.get("ts", 0) >= 0.55 and om.get("rdok", 0) == 1 and -5 <= om.get("gap", 999) <= 21:
                # slightly looser for Davis Cup naming quirks / date-offset cases
                winner, source = om["winner"], f"official_loose_{status}"
            elif om is not None and om.get("winner") in ("1", "2") and om.get("ts", 0) >= 0.4 and om.get("rdok", 0) == 1 and 0 <= om.get("gap", 999) <= 14:
                # looser tournament-name match but same players/round/date window (e.g. ITF/WTA naming)
                winner, source = om["winner"], f"official_loose_{status}"
            else:
                winner, source = None, f"unresolved_{status}"

        # final sanity
        if winner not in ("1", "2"):
            winner = None

        decisions[mid] = {
            "winner": winner, "source": source, "status": status, "detail": detail,
            "official": om,
        }
        stats[source or "none"] += 1

    # Elo calculation
    # Ensure every player has an entry (including those only in metadata or with no rated matches).
    elo = {p: {s: START_ELO for s in SURFACES} for p in players}
    matches_played = {p: {s: 0 for s in SURFACES} for p in players}
    rated_count = 0
    excluded_count = 0

    def match_dt(m):
        d = str(m.get("Date", "")).strip()
        try:
            return datetime.datetime.strptime(d, "%Y%m%d")
        except Exception:
            return datetime.datetime(9999, 1, 1)

    ordered = sorted(meta.values(), key=lambda m: (match_dt(m), m.get("match_id", "")))

    for m in ordered:
        mid = m["match_id"]
        dec = decisions[mid]
        p1 = m.get("Player 1", "").strip()
        p2 = m.get("Player 2", "").strip()
        surface = (m.get("Surface") or "").strip()
        if not p1 or not p2:
            excluded_count += 1
            continue
        # make sure players exist
        for p in (p1, p2):
            if p not in elo:
                elo[p] = {s: START_ELO for s in SURFACES}
                matches_played[p] = {s: 0 for s in SURFACES}
                players.add(p)
        winner = dec["winner"]
        if winner not in ("1", "2"):
            excluded_count += 1
            continue
        if surface not in SURFACES:
            # should not happen per data audit; skip rating but keep players
            excluded_count += 1
            continue

        r1 = elo[p1][surface]
        r2 = elo[p2][surface]
        e1 = 1.0 / (1.0 + 10 ** ((r2 - r1) / 400.0))
        e2 = 1.0 - e1
        s1 = 1.0 if winner == "1" else 0.0
        s2 = 1.0 - s1
        elo[p1][surface] = r1 + K * (s1 - e1)
        elo[p2][surface] = r2 + K * (s2 - e2)
        matches_played[p1][surface] += 1
        matches_played[p2][surface] += 1
        rated_count += 1

    # build output rows
    out_rows = []
    for p in players:
        vals = {s: float(elo[p][s]) for s in SURFACES}
        overall = mean([vals[s] for s in SURFACES])
        total_matches = sum(matches_played[p].values())
        out_rows.append({
            "player": p,
            "preferred_hand": pref_hand(p),
            "elo_hard": round(vals["Hard"], 6),
            "elo_clay": round(vals["Clay"], 6),
            "elo_grass": round(vals["Grass"], 6),
            "elo_overall": round(overall, 6),
            "matches_hard": matches_played[p]["Hard"],
            "matches_clay": matches_played[p]["Clay"],
            "matches_grass": matches_played[p]["Grass"],
            "matches_total": total_matches,
        })

    # sort by overall desc, then name
    out_rows.sort(key=lambda r: (-r["elo_overall"], r["player"].lower()))

    # validate
    names = [r["player"] for r in out_rows]
    assert len(names) == len(set(names)), "Duplicate player names!"
    assert len(names) == len(players)
    for r in out_rows:
        calc_overall = mean([r["elo_hard"], r["elo_clay"], r["elo_grass"]])
        assert abs(r["elo_overall"] - calc_overall) < 1e-6
        for k in ["elo_hard", "elo_clay", "elo_grass", "elo_overall"]:
            assert r[k] == r[k]  # not NaN

    fieldnames = ["player", "preferred_hand", "elo_hard", "elo_clay", "elo_grass", "elo_overall",
                  "matches_hard", "matches_clay", "matches_grass", "matches_total"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    # report
    src_counts = stats.most_common()
    lines = []
    lines.append("Elo build report")
    lines.append(f"Matches in metadata: {len(meta)}")
    lines.append(f"Players (unique): {len(players)}")
    lines.append(f"Rated matches (winner resolved, valid surface): {rated_count}")
    lines.append(f"Excluded from Elo updates (unresolved winner or invalid): {excluded_count}")
    lines.append(f"Output: {OUT_CSV}")
    lines.append("")
    lines.append("Resolution sources:")
    for k, v in src_counts:
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Notes:")
    lines.append("- Elo: standard Elo, start=1500, K=32, per-surface pools (Hard/Clay/Grass).")
    lines.append("- Overall Elo = mean(elo_hard, elo_clay, elo_grass). Players with no matches on a surface remain 1500 for that surface.")
    lines.append("- Matches processed chronologically by date then match_id.")
    lines.append("- Preferred hand: most frequent non-empty hand value from match metadata (R/L/U).")
    lines.append("- Winner resolution: point-tally for complete matches; official Sackmann mirror (Jeff Sackmann tennis_atp/tennis_wta via Aneeshers/tennis-sackmann-archive, CC BY-NC-SA 4.0) for non-complete matches where confidently matched; tb_odd_position uses TB winner/official; manual overrides for a few unresolved cases.")
    lines.append("- Manual exclusions (no reliable winner): 20120106 Doha EXH Tsonga-Edberg (partial, exhibition), 20240121 Punta del Este CH Guillen Meza-Barrios Vera (unfinished TB 5-5, no official), 20251214 Dutch Championships Van Emst-Du Pree (no official), and 7 future 2026 matches with no official result in archive (Wimbledon/Washington/Beijing/Almaty).")
    lines.append("- Manual inclusions: 20011214 St Anton EXH Federer-Hipfl (TB winner), 20211208 French Club Bonzi-Pouille (TB winner), 20120806 Finland F1 Artunedo-Ivanov (Sackmann official RET result).")
    lines.append("- Complete-match official-over-tally overrides (same-event confident): 19940605 RG F Pierce-Sanchez Vicario, 20020203 Milan F Federer-Sanguinetti, 20040731 Canada SF Kiefer-Roddick, 20260311 IW R16 Swiatek-Muchova.")
    lines.append("- Known bad official mappings NOT used for complete-match override: 20030904 Filderstadt F Clijsters-Henin (matched to US Open by name/date heuristic), 20241020 Six Kings Slam F Sinner-Alcaraz (matched to Beijing).")
    lines.append("")
    # top 10
    lines.append("Top 10 by overall Elo:")
    for r in out_rows[:10]:
        lines.append(f"  {r['player']}: overall={r['elo_overall']:.2f} hard={r['elo_hard']:.2f} clay={r['elo_clay']:.2f} grass={r['elo_grass']:.2f} n={r['matches_total']}")

    report = "\n".join(lines) + "\n"
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"Wrote {OUT_CSV}")
    print(f"Rows: {len(out_rows)}")


if __name__ == "__main__":
    main()
