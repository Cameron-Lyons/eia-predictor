from _nn_model import run_nn_forecast

run_nn_forecast(
    csv_path="final_wind.csv",
    date_col="DATE",
    lstm_out_path="../models/wind_lstm.bin",
    ff_out_path="../models/wind_ff.bin",
    modality_label="Wind",
)
