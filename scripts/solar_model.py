from _nn_model import run_nn_forecast

run_nn_forecast(
    csv_path="final_solar.csv",
    date_col="LST_DATE",
    lstm_out_path="../models/solar_lstm.bin",
    ff_out_path="../models/solar_ff.bin",
    modality_label="Solar",
)
