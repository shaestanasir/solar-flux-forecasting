"""
Makes the report figures and summary tables from the result files saved by
run_experiments.py. Well, there's no training here, it takes only a few seconds.
Usage:  python make_figures.py
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

HORIZONS = [1, 27, 45, 60]
MODELS = ["persistence", "recurrence_27d", "moving_avg_30d", "ridge",
          "lstm", "sinet", "hybrid_sinet_lstm"]
NICE_NAMES = {"persistence": "Persistence (previous day)",
              "recurrence_27d": "27-day recurrence",
              "moving_avg_30d": "30-day average",
              "ridge": "Ridge regression",
              "lstm": "My LSTM",
              "sinet": "SINet (paper)",
              "hybrid_sinet_lstm": "Hybrid SINet + LSTM"}
PERIODS = {"test_2009_2021": "Test 2009-2021 (paper's period)",
           "extension_2022_now": "New data 2022 - Oct 2026"}

table = pd.read_csv(os.path.join(RESULTS_DIR, "results_by_year_and_overall.csv"))
table["year"] = table["year"].astype(str)
overall = table[table["year"] == "all"]
by_year = table[table["year"] != "all"].copy()
by_year["year"] = by_year["year"].astype(int)

# figure 1: error against forecast horizon (note the two y axes differ)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (period, title) in zip(axes, PERIODS.items()):
    for model in MODELS:
        d = overall[(overall["period"] == period) & (overall["model"] == model)]
        d = d.set_index("horizon").loc[HORIZONS]
        style = "-" if model in ["sinet", "ridge", "lstm", "hybrid_sinet_lstm"] else "--"
        ax.plot(list(range(len(HORIZONS))), d["rmse"].values, style, marker="o",
                label=NICE_NAMES[model])
    ax.set_xticks(range(len(HORIZONS)))
    ax.set_xticklabels([str(h) for h in HORIZONS])
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel("RMSE (sfu)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_rmse_vs_horizon.png"), dpi=200)
plt.close()


def year_figure(h, filename):
    plt.figure(figsize=(9, 4))
    for model in ["persistence", "ridge", "lstm", "sinet", "hybrid_sinet_lstm"]:
        d = by_year[(by_year["horizon"] == h) & (by_year["model"] == model)].sort_values("year")
        plt.plot(d["year"].values, d["rmse"].values, marker="o", label=NICE_NAMES[model])
    plt.axvline(2021.5, color="grey", linestyle=":")
    plt.xticks(list(range(2009, 2027, 2)))
    plt.text(2021.6, plt.ylim()[1] * 0.95, "new data\n(not in paper)", fontsize=8, va="top")
    plt.xlabel("Year of the forecast target (2026 is only a partial year)")
    plt.ylabel("RMSE (sfu)")
    plt.title("Error by year, " + str(h) + " days ahead")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, filename), dpi=200)
    plt.close()


year_figure(60, "fig2_rmse_by_year_60days.png")
year_figure(27, "fig3_rmse_by_year_27days.png")

# summary table for the report
summary = overall[["period", "horizon", "model", "n", "rmse", "mae", "mape",
                   "skill_vs_persistence"]].copy()
summary["model"] = summary["model"].map(NICE_NAMES)
summary.to_csv(os.path.join(FIG_DIR, "summary_table.csv"), index=False)

pd.set_option("display.width", 200)
for period, title in PERIODS.items():
    d = overall[overall["period"] == period]
    print("\nRMSE (sfu) -", title)
    print(d.pivot(index="model", columns="horizon", values="rmse").loc[MODELS].round(2).to_string())

# in how many separate years is model A better than model B?
pairs = [("sinet", "ridge"), ("sinet", "persistence"), ("lstm", "sinet"),
         ("hybrid_sinet_lstm", "sinet"), ("hybrid_sinet_lstm", "ridge")]
rows = []
for period in PERIODS:
    for h in HORIZONS:
        for a, b in pairs:
            sel = by_year[(by_year["period"] == period) & (by_year["horizon"] == h)]
            da = sel[sel["model"] == a].set_index("year")["rmse"]
            db = sel[sel["model"] == b].set_index("year")["rmse"]
            both = da.index.intersection(db.index)
            rows.append(dict(period=period, horizon=h, model_A=a, model_B=b,
                             years_A_better=int((da[both] < db[both]).sum()),
                             years_total=len(both)))
wins_table = pd.DataFrame(rows)
wins_table.to_csv(os.path.join(FIG_DIR, "years_won.csv"), index=False)
print("\nIn how many years is A better (lower RMSE) than B?")
print(wins_table.to_string(index=False))

print("\nDone. Figures and tables are in the '" + FIG_DIR + "' folder.")
