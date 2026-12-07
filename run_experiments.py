"""
Forecasting daily F10.7 solar radio flux.

Compares the paper's SINet (Wang et al., 2026) with simple baselines, ridge
regression and my own LSTM, All models were compared using the same test days..

Usage:  python run_experiments.py           (full run, slow)
        python run_experiments.py --quick   (just checks whether the code runs)
"""
import os
import sys
import time
import math
import pickle
import itertools
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

# paper's code, also needed so torch.load can rebuild their saved models
import utils
from utils import Model, TimesBlock, DataEmbedding, Inception_Block_V1  # noqa: F401

# settings
QUICK = "--quick" in sys.argv

SW_PATH = "data/SW-All.csv"
SW_URL = "https://celestrak.org/SpaceData/SW-All.csv"
PAPER_TEST_CSV = "data/F10.7_test.csv"
PAPER_SCALER_FILE = "data/F10.7_preprocess.pkl"
RESULTS_DIR = "results_quick" if QUICK else "results"
MODEL_DIR = "my_models_quick" if QUICK else "my_models"

HORIZONS = [1, 27, 45, 60]
SEQ = 30      # days of history, same as the paper
MAXH = 60     # my LSTM predicts 60 days at once

TRAIN_VAL_END = "2008-12-31"
TEST_START, TEST_END = "2009-01-01", "2021-12-30"   # same target days as the paper's script
EXT_START = "2022-01-01"

SEEDS = [0] if QUICK else [0, 1, 2]
if QUICK:
    GRID = [dict(hidden=32, layers=1, dropout=0.0, lr=0.001)]
else:
    GRID = [dict(hidden=h, layers=l, dropout=0.2, lr=0.001)
            for h, l in itertools.product([32, 64, 128], [1, 2])]
MAX_EPOCHS = 3 if QUICK else 60
PATIENCE = 8
BATCH = 64

# SINet results I got earlier with the authors' own test script
MY_REPRODUCED_RMSE = {1: 3.8801, 27: 13.7411, 45: 15.0921, 60: 16.3241}

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# The authors pickled whole model objects that point to a class called Config in their main script, so it has to exist here too or torch.load fails.
class Config:
    seq_len = SEQ
    pred_len = 1
    enc_in = 1
    c_out = 1
    d_model = 32
    d_ff = 64
    num_kernels = 6
    e_layers = 2
    top_k = 3
    task_name = "long_term_forecast"
    dropout = 0.3
    label_len = 1
    freq = "d"
    embed = "timeF"


# data
def load_data():
    """One F10.7 value per day (NaN where missing)."""
    if not os.path.exists(SW_PATH):
        sys.exit("data/SW-All.csv is missing. Copy your saved file there. "
                 "Do not re-download it, that changes the 2022+ numbers.")

    sw = pd.read_csv(SW_PATH)
    sw.columns = [c.strip() for c in sw.columns]
    sw["DATE"] = pd.to_datetime(sw["DATE"])
    sw = sw.drop_duplicates("DATE").set_index("DATE").sort_index()
    values = sw["F10.7_ADJ"].astype(float)

    # PRD / PRM rows are predictions, not measurements
    flag = sw["F10.7_DATA_TYPE"].astype(str).str.strip()
    print("Row types:", flag.value_counts().to_dict())
    values[flag.isin(["PRD", "PRM"])] = np.nan
    values[values <= 0] = np.nan

    all_days = pd.date_range(values.index.min(), values.index.max(), freq="D")
    values = values.reindex(all_days)
    values = values.loc[:values.last_valid_index()]

    # flare bursts show up as huge one-day spikes, so drop any day that is
    # more than 1.5x the median of the 15 days around it
    median_15 = values.rolling(15, center=True, min_periods=5).median()
    spikes = values > 1.5 * median_15
    print("Spike days removed:", int(spikes.sum()), "| biggest ones:")
    print(values[spikes].sort_values(ascending=False).head(5).to_string())
    values[spikes] = np.nan

    # where the paper's test file has data (2008-10-04 to 2021-12-31) use it,
    # so the SINet numbers can be compared with the paper directly
    paper = pd.read_csv(PAPER_TEST_CSV)
    paper["date"] = pd.to_datetime(paper["date"])
    value_col = [c for c in paper.columns if c != "date"][0]
    paper = paper.drop_duplicates("date").set_index("date")[value_col].astype(float)
    diff = (values.reindex(paper.index) - paper).abs().mean()
    print("Paper file has", int(paper.isna().sum()), "empty days. Mean difference to my "
          "cleaned data:", round(float(diff), 2), "sfu")
    values.loc[paper.index] = paper.values

    print("Data from", values.index[0].date(), "to", values.index[-1].date(),
          "| missing days:", int(values.isna().sum()),
          "| min:", round(float(values.min()), 1), "max:", round(float(values.max()), 1))
    return values


def get_inputs(values, last_days):
    # the 30 values ending on each last day
    return np.array([values[t - SEQ + 1: t + 1] for t in last_days])


def get_targets(values, last_days, n_ahead):
    return np.array([values[t + 1: t + 1 + n_ahead] for t in last_days])


def has_nan(a):
    return np.isnan(a).any(axis=1)


def get_metrics(y_true, y_pred):
    error = y_pred - y_true
    return dict(rmse=float(np.sqrt(np.mean(error ** 2))),
                mae=float(np.mean(np.abs(error))),
                mape=float(np.mean(np.abs(error) / y_true) * 100))


# LSTM
class MyLSTM(nn.Module):
    def __init__(self, hidden, layers, dropout):
        super().__init__()
        if layers == 1:
            dropout = 0.0   # pytorch only uses dropout between stacked layers
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, MAXH)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.out(output[:, -1])


def train_lstm(cfg, seed, X_train, Y_train, X_val, Y_val):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MyLSTM(cfg["hidden"], cfg["layers"], cfg["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()

    Xt = torch.tensor(X_train[:, :, None], dtype=torch.float32)
    Yt = torch.tensor(Y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val[:, :, None], dtype=torch.float32)
    Yv = torch.tensor(Y_val, dtype=torch.float32)

    best_loss, best_weights, bad_epochs, epochs_done = np.inf, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        epochs_done = epoch + 1
        model.train()
        order = torch.randperm(len(Xt))
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            optimizer.zero_grad()
            loss = loss_fn(model(Xt[idx]), Yt[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), Yv).item()

        # early stopping on the validation loss
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    model.load_state_dict(best_weights)
    model.eval()
    return model, best_loss, epochs_done


def predict_lstm(model, X):
    results = []
    with torch.no_grad():
        for start in range(0, len(X), 1024):
            batch = torch.tensor(X[start:start + 1024, :, None], dtype=torch.float32)
            results.append(model(batch).numpy())
    return np.concatenate(results, axis=0)


#  SINet
def load_sinet_models():
    models = {}
    for h in HORIZONS:
        Config.pred_len = h
        path = "models/SINet_" + str(h) + "_interval_F10.pth"
        models[h] = utils.load_sinet_model(path, Config(), torch.device("cpu"))
    return models


def predict_sinet(model, raw_inputs, scaler):
    # SINet picks its periods from the whole batch, so the batch size changes
    # the output. The authors use 32 in date order, so I do the same.
    scaled = scaler.transform(raw_inputs.reshape(-1, 1)).reshape(raw_inputs.shape)
    out_last_day = []
    with torch.no_grad():
        for start in range(0, len(scaled), 32):
            batch = torch.tensor(scaled[start:start + 32, :, None], dtype=torch.float32)
            out = model(batch, None, None, None)
            out_last_day.append(out.numpy()[:, -1, 0])
    pred = np.concatenate(out_last_day)
    return scaler.inverse_transform(pred.reshape(-1, 1)).flatten()


# main
def main():
    start_time = time.time()
    if QUICK:
        print("*** QUICK MODE: numbers are not final ***")

    # load SINet first so a broken setup fails in the first minute
    print("\n[1] Loading the paper's SINet models ...")
    with open(PAPER_SCALER_FILE, "rb") as f:
        paper_scaler = pickle.load(f)["scaler"]
    sinet_models = load_sinet_models()
    print("    loaded horizons:", list(sinet_models.keys()))

    print("\n[2] Loading data ...")
    series = load_data()
    dates = series.index
    values = series.values.astype(float)

    # time-based split of 1957-2008: first 90% train, last 10% validation
    last_tv = int(np.where(dates <= pd.Timestamp(TRAIN_VAL_END))[0][-1])
    first_val = int(0.9 * (last_tv + 1))
    last_train = first_val - 1
    print("\n[3] Train:", dates[0].date(), "to", dates[last_train].date(),
          "| Validation:", dates[first_val].date(), "to", dates[last_tv].date())

    # scaler is fitted on the training years only
    vmin = np.nanmin(values[:last_train + 1])
    vmax = np.nanmax(values[:last_train + 1])
    scaled = (values - vmin) / (vmax - vmin)
    print("    scaler (train only): min =", round(vmin, 1), "max =", round(vmax, 1))

    # a window is only used if all 60 target days are inside its own part
    train_days = np.arange(SEQ - 1, last_train - MAXH + 1)
    X_train = get_inputs(scaled, train_days)
    Y_train = get_targets(scaled, train_days, MAXH)
    keep = ~(has_nan(X_train) | has_nan(Y_train))
    X_train, Y_train = X_train[keep], Y_train[keep]

    val_days = np.arange(last_train, last_tv - MAXH + 1)
    X_val = get_inputs(scaled, val_days)
    Y_val = get_targets(scaled, val_days, MAXH)
    keep = ~(has_nan(X_val) | has_nan(Y_val))
    X_val, Y_val = X_val[keep], Y_val[keep]
    print("    training windows:", len(X_train), "| validation windows:", len(X_val))

    print("\n[4] Ridge regression ...")
    ridge_models = {}
    for h in HORIZONS:
        best_error = np.inf
        for alpha in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
            r = Ridge(alpha=alpha).fit(X_train, Y_train[:, h - 1])
            error = np.mean((r.predict(X_val) - Y_val[:, h - 1]) ** 2)
            if error < best_error:
                best_error, ridge_models[h], best_alpha = error, r, alpha
        print("    horizon", h, "-> best alpha", best_alpha)

    print("\n[5] Tuning the LSTM on the validation set (", len(GRID), "settings ) ...")
    val_scores = []
    for cfg in GRID:
        _, val_loss, epochs = train_lstm(cfg, 0, X_train, Y_train, X_val, Y_val)
        val_scores.append(val_loss)
        print("   ", cfg, "-> val loss", round(val_loss, 6), "(", epochs, "epochs )",
              int(time.time() - start_time), "s")
    best_cfg = GRID[int(np.argmin(val_scores))]
    print("    best setting:", best_cfg)

    print("\n[6] Training the final LSTMs (", len(SEEDS), "seeds ) ...")
    lstm_models = {}
    for seed in SEEDS:
        model, val_loss, epochs = train_lstm(best_cfg, seed, X_train, Y_train, X_val, Y_val)
        lstm_models[seed] = model
        torch.save({"state_dict": model.state_dict(), "config": best_cfg,
                    "scaler_min": vmin, "scaler_max": vmax},
                   os.path.join(MODEL_DIR, "lstm_seed" + str(seed) + ".pt"))
        print("    seed", seed, "val loss", round(val_loss, 6), "(", epochs, "epochs )")

    print("\n[7] Evaluation ...")
    periods = {
        "test_2009_2021": (pd.Timestamp(TEST_START), pd.Timestamp(TEST_END)),
        "extension_2022_now": (pd.Timestamp(EXT_START), dates[-1]),
    }
    rows = []

    def save_result(period, h, model_name, seed, target_dates, y_true, y_pred):
        years = target_dates.year.values
        groups = [("all", np.ones(len(y_true), dtype=bool))]
        for yr in np.unique(years):
            groups.append((int(yr), years == yr))
        for year, mask in groups:
            row = dict(period=period, year=year, horizon=h, model=model_name,
                       seed=seed, n=int(mask.sum()))
            row.update(get_metrics(y_true[mask], y_pred[mask]))
            rows.append(row)

    for period, (start_date, end_date) in periods.items():
        for h in HORIZONS:
            # T = day being predicted, t = last day the model gets to see
            T = np.where((dates >= start_date) & (dates <= end_date))[0]
            t = T - h
            T, t = T[t >= SEQ - 1], t[t >= SEQ - 1]

            raw_inputs = get_inputs(values, t)
            y_true = values[T]
            ok = ~(has_nan(raw_inputs) | np.isnan(y_true))
            T, t, raw_inputs, y_true = T[ok], t[ok], raw_inputs[ok], y_true[ok]
            scaled_inputs = (raw_inputs - vmin) / (vmax - vmin)
            target_dates = dates[T]

            # recurrence = same point one (or more) solar rotations earlier,
            # smallest multiple of 27 days that is not shorter than the horizon
            lag = 27 * math.ceil(h / 27)
            predictions = {
                "persistence": raw_inputs[:, -1],
                "recurrence_27d": values[T - lag],
                "moving_avg_30d": raw_inputs.mean(axis=1),
                "ridge": ridge_models[h].predict(scaled_inputs) * (vmax - vmin) + vmin,
                "sinet": predict_sinet(sinet_models[h], raw_inputs, paper_scaler),
            }
            for name, y_pred in predictions.items():
                save_result(period, h, name, 0, target_dates, y_true, y_pred)
            for seed, model in lstm_models.items():
                y_pred = predict_lstm(model, scaled_inputs)[:, h - 1] * (vmax - vmin) + vmin
                save_result(period, h, "lstm", seed, target_dates, y_true, y_pred)
                # my modification: plain 50/50 average, nothing tuned
                y_blend = 0.5 * predictions["sinet"] + 0.5 * y_pred
                save_result(period, h, "hybrid_sinet_lstm", seed, target_dates, y_true, y_blend)

            print("   ", period, "horizon", h, ":", len(y_true), "samples for every model")

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RESULTS_DIR, "all_results_raw.csv"), index=False)

    # only the LSTM has several seeds, so this averages over them
    table = raw.groupby(["period", "year", "horizon", "model"], sort=False).agg(
        n=("n", "first"),
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae=("mae", "mean"), mae_sd=("mae", "std"),
        mape=("mape", "mean"), mape_sd=("mape", "std")).reset_index()

    # skill: 0 = no better than persistence, 1 = perfect, below 0 = worse
    persistence_rmse = table[table.model == "persistence"].set_index(["period", "year", "horizon"])["rmse"]
    skill = []
    for r in table.itertuples():
        skill.append(1 - r.rmse / persistence_rmse.loc[(r.period, r.year, r.horizon)])
    table["skill_vs_persistence"] = skill
    table = table.round(4)

    table.to_csv(os.path.join(RESULTS_DIR, "results_by_year_and_overall.csv"), index=False)
    overall = table[table.year == "all"].drop(columns="year")
    overall.to_csv(os.path.join(RESULTS_DIR, "results_overall.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for period in periods:
        print("\n=====", period, "(all years together) =====")
        print(overall[overall.period == period].drop(columns="period").to_string(index=False))

    print("\n[8] Sanity check: SINet RMSE on 2009-2021 vs the authors' own script")
    for h in HORIZONS:
        now = overall[(overall.period == "test_2009_2021") & (overall.horizon == h)
                      & (overall.model == "sinet")]["rmse"].values[0]
        before = MY_REPRODUCED_RMSE[h]
        note = "OK" if abs(now - before) < 0.3 else "DIFFERENT - check the data"
        print("    horizon", h, ": now", now, "| expected", before, "|", note)

    print("\nDone in", round((time.time() - start_time) / 60, 1), "minutes.")
    print("Tables are in '" + RESULTS_DIR + "', LSTM models in '" + MODEL_DIR + "'.")
    if QUICK:
        print("(Quick run: the numbers are NOT final.)")


class Tee:
    """Prints to the screen and to a log file at the same time."""
    def __init__(self, *files):
        self.files = files

    def write(self, text):
        for f in self.files:
            f.write(text)

    def flush(self):
        for f in self.files:
            f.flush()


if __name__ == "__main__":
    with open(os.path.join(RESULTS_DIR, "run_log.txt"), "w") as log:
        sys.stdout = Tee(sys.__stdout__, log)
        main()
        sys.stdout = sys.__stdout__
