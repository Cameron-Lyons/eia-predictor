from _sine_model import run_sine_fit

run_sine_fit(
    csv_path="../data/final_wind.csv",
    date_col="DATE",
    guess_freq=1 / 50,
    out_path="../models/wind_sine.json",
    modality_label="Wind",
)
