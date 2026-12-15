from _sine_model import run_sine_fit

run_sine_fit(
    csv_path="../data/final_solar.csv",
    date_col="LST_DATE",
    guess_freq=1 / 59,
    out_path="../models/solar_sine.json",
    modality_label="Solar",
)
