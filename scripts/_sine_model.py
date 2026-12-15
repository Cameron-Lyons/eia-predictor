from json import dump
import numpy as np
import pandas as pd
import pylab as plt
from scipy.optimize import leastsq
from sklearn.metrics import r2_score


def run_sine_fit(csv_path, date_col, guess_freq, out_path, modality_label):
    df = pd.read_csv(csv_path)

    df[date_col] = pd.to_datetime(df[date_col])
    df[date_col] = (df[date_col] - df[date_col].min()).dt.days

    avg_df = df.groupby(date_col).mean()
    data = avg_df.dropna(subset=["generation"])
    t = data.index
    data = data["generation"]

    guess_mean = np.mean(data) - 1000
    guess_phase = -300
    guess_amp = 2000
    guess_increase = 2.5

    optimize_func = lambda x: x[0] * np.sin(x[1] * t + x[2]) + x[3] + t * x[4] - data
    est_amp, est_freq, est_phase, est_mean, est_increase = leastsq(
        optimize_func, [guess_amp, guess_freq, guess_phase, guess_mean, guess_increase]
    )[0]

    data_fit = est_amp * np.sin(est_freq * t + est_phase) + est_mean + t * est_increase

    model_parameters = {
        "est_amp": est_amp,
        "est_freq": est_freq,
        "est_phase": est_phase,
        "est_mean": est_mean,
        "est_increase": est_increase,
    }
    dump(model_parameters, out_path)

    score = r2_score(data, data_fit)
    print("The r2 score of the model is {:.3f}".format(score))

    plt.plot(t, data, '.', label="actual")
    plt.plot(t, data_fit, label="predicted")
    plt.legend()
    plt.title("Sine Curve Fit to {} Power Generation".format(modality_label))
    plt.show()
