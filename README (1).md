# 🎾 Tennis Match Winner Predictor

A desktop app that predicts tennis match winners using surface-specific Elo ratings and a decision tree model, for both men’s and women’s matches.

## Features

- Predict a single match by player names, surface (Hard, Clay, Grass), gender and format (best of 3 or 5)
- Predict a batch of matches from a CSV file
- Simulate a knockout bracket from a list of players
- Fuzzy player-name matching with suggestions
- Bracket diagram drawn inside the app

## How it works

1. `build_player_elo.py` determines each match winner from point-by-point data, cross-checked against official results, then computes Elo ratings per surface (start 1500, K = 40). Overall Elo is the mean of the three surface ratings.
2. `train_winner_model.py` rebuilds the matches in date order, so each training row uses only ratings from before that match, and trains a `DecisionTreeClassifier` (`max_depth=6`, `min_samples_leaf=50`).
3. `tennis_predictor_app.py` loads the current ratings and the model in a Tkinter GUI. It runs the model with both player orders and averages the results, so swapping the names doesn’t change the prediction.

## Model performance

These figures are for the decision tree alone, without the app’s order averaging.

| Metric | Value |
|---|---|
| Matches in dataset | 12,418 |
| Train / test split | 80 / 20, random, stratified |
| Accuracy | 66.3% |
| ROC AUC | 0.724 |

The ratings file covers 1,787 players.

## Project structure

```
├── tennis_predictor_app.py    # GUI application
├── build_player_elo.py        # Builds Elo ratings from raw data
├── train_winner_model.py      # Builds the dataset and trains the model
├── player_elo_ratings.csv     # Current player ratings
├── winner_model.joblib        # Trained model
└── winner_model_meta.pkl      # Metrics and feature list
```

## Getting started

You need Python 3 with Tkinter. The model was saved with scikit-learn 1.9.1, so install that version.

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

**Player list** for bracket simulation (players meet in the order listed; surface, gender and format apply to the whole bracket):

```csv
player
Jannik Sinner
Novak Djokovic
Carlos Alcaraz
Roger Federer
```

## Rebuilding the ratings and model

The raw data is not included. Place these next to the scripts:

- Match Charting Project files: `charting-m-matches.csv`, `charting-w-matches.csv` and `charting-*-points-*.csv` (or merged `matches.csv` and `points.csv`)
- `official_matched4.pkl` (optional): matched official results. The script that creates it is not included, so results may differ without it.

```bash
python build_player_elo.py
python train_winner_model.py
```

## Limitations

- The probabilities come from a shallow tree, so different matchups often get identical values.
- The random split lets the model train on matches played after some test matches, so accuracy on future matches may differ.
- Ratings come from volunteer-charted matches, not complete ATP/WTA records.
- Injuries, recent form and head-to-head record are not modeled.
- Bracket byes are added at the end of the list, and there is no seeding.

## Data credits

- [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) by Jeff Sackmann and volunteers
- Jeff Sackmann’s `tennis_atp` and `tennis_wta` data, via the `Aneeshers/tennis-sackmann-archive` mirror

The source data is licensed CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike).
