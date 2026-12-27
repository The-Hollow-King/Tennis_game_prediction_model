# 🎾 Tennis Match Winner Predictor

A desktop app that predicts tennis match winners using Elo ratings, recent form, head-to-head records, serve and return statistics, and a gradient boosting model, for both men’s and women’s matches.

## Features

- Predict a single match by player names, surface (Hard, Clay, Grass), gender and format (best of 3 or 5)
- Probabilistic simulation (on by default): the winner is drawn at random according to the predicted probability, so results can differ between runs. Untick it to always pick the more likely player
- Predict a batch of matches from a CSV file, or simulate a knockout bracket from a list of players
- Re-run the loaded CSV without selecting it again
- Search for players, with suggestions for misspelled or partial names
- View or clear a log of the current session’s predictions (not saved to disk)
- Bracket diagram drawn inside the app

## How it works

1. `build_player_elo.py` determines each match winner from point-by-point data, cross-checked against official results, then computes Elo ratings per surface (start 1500, K = 40).
2. `train_winner_model.py` goes through the matches in date order and builds each row from earlier matches only:
   - surface and overall Elo, win rates and recent form
   - head-to-head record, rest days and recent workload
   - rolling serve and return statistics
   - surface, gender, format, playing hand and tournament context

   It trains a `HistGradientBoostingClassifier` and saves the model, its metadata and a snapshot of player statistics (`app_state.pkl`).
3. `tennis_predictor_app.py` loads these in a Tkinter GUI and builds the same features for the two players you choose. It runs the model with both player orders and averages the results, so swapping the names doesn’t change the probabilities.

## Model performance

Time-based split: trained on the oldest 80% of 12,418 matches and tested on the newest 20%.

| Metric | Value |
|---|---|
| Accuracy | 69.2% |
| ROC AUC | 0.755 |
| Log loss | 0.586 |
| Brier score | 0.201 |

For reference, a random 80/20 split gives 67.9% accuracy and 0.742 AUC. The model uses 139 features, and the ratings file covers 1,787 players.

These are offline test results for the model alone, without the app’s order averaging. Predictions made in the app may be less accurate (see Limitations).

## Project structure

```
├── tennis_predictor_app.py    # GUI application
├── build_player_elo.py        # Builds Elo ratings from raw data
├── train_winner_model.py      # Builds features and trains the model
├── player_elo_ratings.csv     # Current player ratings
├── app_state.pkl              # Player form, head-to-head and serve/return snapshot
├── winner_model.joblib        # Trained model
├── winner_model_meta.pkl      # Metrics and feature list
└── model_accuracy_plan.txt    # Notes on improving accuracy
```

## Getting started

You need Python 3 with Tkinter. The model was saved with scikit-learn 1.9.1, so install that version.
Also, these files are required if you want to run this program on your pc
- tennis_predictor_app.py
- winner_model.joblib (trained model)
- winner_model_meta.pkl (feature/metadata)
- app_state.pkl (player history/state used to build features like form, H2H, rolling serve/return stats)
- player_elo_ratings.csv (player list + Elo/hand/match-count info; the app loads this on startup)

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas joblib matplotlib scikit-learn==1.9.1
python tennis_predictor_app.py
```

On Debian or Ubuntu, if Tkinter is missing: `sudo apt install python3-tk`.

> **Security note:** `.pkl` and `.joblib` files can run code when loaded. Only load files you trust.

## CSV input formats

**Match list** (`surface`, `gender` and `best_of` are optional and default to the app’s selections):

```csv
round,player1,player2,surface,gender,best_of
SF,Jannik Sinner,Novak Djokovic,Hard,M,5
SF,Carlos Alcaraz,Roger Federer,Hard,M,5
```

**Player list** for bracket simulation (players meet in the order listed). The optional `surface`, `gender` and `best_of` columns apply to the whole bracket:

```csv
player,surface,gender,best_of
Jannik Sinner,Hard,M,5
Novak Djokovic,,,
Carlos Alcaraz,,,
Roger Federer,,,
```

## Rebuilding the ratings and model

The raw data is not included. Place these next to the scripts:

- Match Charting Project files: `charting-m-matches.csv`, `charting-w-matches.csv` and `charting-*-points-*.csv` (or merged `matches.csv` and `points.csv`)
- Combined men’s and women’s stats files, named `stats-Overview.csv`, `stats-ServeBasics.csv` and `stats-ReturnOutcomes.csv`. Without them, training still runs but uses default serve and return values
- `official_matched4.pkl` (optional): matched official results. The script that creates it is not included, so results may differ without it

```bash
python build_player_elo.py
python train_winner_model.py
```

## Limitations

- The app has no tournament or round input, so it uses fixed values for those features.
- Rest days and recent workload are counted from today’s date, so they lose meaning as the data gets older.
- The saved model is trained on the oldest 80% of matches only.
- Ratings and statistics come from volunteer-charted matches, not complete ATP/WTA records.
- Injuries and official rankings are not modeled.
- Bracket byes are added at the end of the list, and there is no seeding.

## Data credits

- [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) by Jeff Sackmann and volunteers
- Jeff Sackmann’s `tennis_atp` and `tennis_wta` data, via the `Aneeshers/tennis-sackmann-archive` mirror

The source data is licensed CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike).
