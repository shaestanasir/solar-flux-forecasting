# Do Deep Networks Beat Simple Baselines for Solar Flux Forecasting?

Reproducing and extending **SINet** (Wang et al., 2026), a deep learning model that forecasts the F10.7 solar radio flux 1 to 60 days ahead.

![RMSE against forecast horizon](figures/fig1_rmse_vs_horizon.png)

## The question
SINet is a large TimesNet-type network (approx. 2.4 million parameters). The paper says it outperforms ARIMA, LSTM, CNN and TCN models. So I asked myself, what is the answer to...
1. Can the results of the paper be reproduced?
2. Does SINet provide any significant advantages over much simpler models?
3. If it works on newer data (2022 to October 2026)?

## What I did
- **Reproduced** the authors' published results for F10.7, using their published models. My numbers match the paper at all four horizons (RMSE 3.88, 13.74, 15.09 and 16.32 sfu at 1, 27, 45 and 60 days).
- **Cleaned** CelesTrak F10.7 data from 1957 to October 2026: removed predicted rows and 19 flare-burst spike days.
- **Built simple baselines:** yesterday's value (persistence), the value one solar rotation ago (27-day recurrence) and the 30-day average.
- **Trained** a ridge regression model and my own **PyTorch LSTM** (tried 6 settings, picked the best on validation data, trained with 3 seeds).
- **Tried a hybrid:** a 50/50 average of SINet and my LSTM.
- **Tested everything on new data** from 2022 to October 2026, around the peak of Solar Cycle 25.

## Key results
RMSE at the 60-day horizon (sfu, lower is better):

| Model | 2009–2021 (paper's period) | 2022–Oct 2026 (new data) |
|---|---|---|
| Persistence (yesterday's value) | 18.66 | 36.71 |
| 30-day average | 16.85 | 31.46 |
| Ridge regression | 16.29 | **31.11** |
| My LSTM | 16.31 | 31.74 |
| SINet (paper) | 16.32 | 31.90 |
| Hybrid SINet + LSTM | **16.20** | 31.45 |

## What I found
- **SINet is not clearly better than simple models.** Its RMSE is almost the same as ridge regression, which has only 31 numbers. SINet does better on MAPE and MAE, mostly in quiet solar years.
- **Long-range forecasting is hard.** At 27–60 days, every learned model beats "use yesterday's value" by only 10–20%.
- **Errors roughly double on the new data**, and ridge regression has the lowest RMSE at 27–60 days there.
- **The hybrid** was best at 45 and 60 days on the paper's period, but only by about 0.1 sfu, which is smaller than the difference between my LSTM's random seeds. So I don't count it as a real improvement.

## Built with
Python · PyTorch · scikit-learn · pandas · NumPy · Matplotlib

## Files
| File / folder | What it is |
|---|---|
| `run_experiments.py` | My experiments: baselines, ridge, LSTM, hybrid and new-data tests |
| `make_figures.py` | Makes the charts in `figures/` |
| `run_all.bat` | Runs everything in one go (Windows) |
| `results/` | My result tables |
| `figures/` | Charts |
| `my_models/` | My trained LSTM models |
| Everything else | From the original SINet release (see `SINet_original_README.md`), with small fixes so it runs |

## How to run
1. Install the packages:
   pip install -r requirements.txt
2. The SINet pretrained models are not included here because of size. Download them from the authors' Zenodo page (https://doi.org/10.5281/zenodo.20274899) and put them in a folder called `models`.
3. Run everything (Windows):
   run_all.bat

## Credits
- **Original SINet model, code, pretrained models and test file:** Wang et al. (2026), *Daily predictions of F10.7 and F30 solar indices with deep learning*, arXiv:2604.10045. Code on Zenodo: https://doi.org/10.5281/zenodo.20274899 (CC BY 4.0).
- **F10.7 data:** CelesTrak, https://celestrak.org/SpaceData/

Made for the COMP1818 AI Applications module at the University of Greenwich.
