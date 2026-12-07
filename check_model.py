import joblib

# load the saved file
saved = joblib.load("bpnn_bank_model.joblib")

model = saved["model"]       # the trained network
scaler = saved["scaler"]     # the scaler
columns = saved["columns"]   # the column names

print("Model:", model)
print("Number of input columns:", len(columns))
print("First 10 columns:", columns[:10])
print("Hidden layers:", model.hidden_layer_sizes)
print("Activation:", model.activation)