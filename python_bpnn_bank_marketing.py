# ISP560 Group Project - BPNN classifier on UCI Bank Marketing dataset
# Goal: predict whether a client subscribes to a term deposit (y = yes/no)

import time                         # A stopwatch, used to measure the time taken to train the model
import joblib                       # saves and loads the model
import copy                         # to make a copy of the model
import os                           # to make folders for results
import numpy as np                  # tools for numbers and maths
import pandas as pd                 # tools for dataframes and data analysis
import matplotlib                   # to plot chart and graphs
matplotlib.use('Agg')               # Use("Agg") to save chart as image file
import matplotlib.pyplot as plt     # tools for plotting chart and graphs

from sklearn.model_selection import train_test_split, GridSearchCV        # tools for splitting data into training and testing sets, and hyperparameter tuning
from sklearn.preprocessing import MinMaxScaler                            # Shrinks numbers to the range of 0 to 1, which is required for BPNN.
from sklearn.neural_network import MLPClassifier                          # BPNN classifier - The neural network itself (MLP = Multi-Layer Perceptron)
from sklearn.utils import resample                                        # duplicates rows
from sklearn.linear_model import LogisticRegression                       # for comparison with BPNN
from sklearn.ensemble import RandomForestClassifier                       # for comparison with BPNN
from sklearn.metrics import log_loss                                      # report card calculations
import copy                                                               # keep a copy of the original dataframe before we modify it
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, classification_report, roc_curve)

SEED = 42                            # random seed for reproducibility
DATA_FILE = "bank_marketing.xlsx"    # path to the dataset file
np.random.seed(SEED)                 # set the random seed for numpy

CSV_DIR = "Result_tables"                # all result tables (.csv) go here
PLOT_DIR = "Plot_images"                 # all charts (.png) go here
os.makedirs(CSV_DIR, exist_ok=True)      # make the folder (if it already exists, no problem)
os.makedirs(PLOT_DIR, exist_ok=True)

# 1.LOAD the dataset

if DATA_FILE.endswith(".xlsx"):
    df = pd.read_excel(DATA_FILE, sheet_name="Bank_marketing_sheet")
else:
    df = pd.read_csv(DATA_FILE, sep=";")

print("Shape (num of rows & num of columns):", df.shape)                     # df.shape for the dataset, which is a tuple of (number of rows, number of columns)
print("Class balance:\n", df["y"].value_counts(normalize=True).round(3))     # count how many "no" and "yes" there are, shown as proportions (e.g. 0.883 = 88.3%)



# 2. PRE-PROCESSING the dataset (nomninal to numeric)

# 2.1 Remove "duration". Because we only know it after the call, so using it to predict the call result is cheating. DATA LEAKAGE.

df = df.drop(columns=["duration"])

# 2.2  Target column: turn "no" into 0 and "yes" into 1 for column "y", default, housing and loan.

# for column "y"
df["y"] = df["y"].map({"no": 0, "yes": 1})

# for column default, housing and loan.
for column in ["default", "housing", "loan"]:
    df[column] = df[column].map({"no": 0, "yes": 1})

# 2.3 Education has a natural ORDER (primary < secondary < tertiary), so we use numbers 1, 2, 3. "unknown" becomes 0.

df["education_unknown"] = (df["education"] == "unknown").astype(int)   # astype(int) converts type data to integer (true = 1, false = 0). 
df["education"] = df["education"].map({"unknown": 0, "primary": 1, "secondary": 2, "tertiary": 3})

# 2.4 Columns pdays = -1 means "days since the customer was last contacted.", so make a flag column (1 = was contacted before, 0 = never), then replace -1 with 0.

df["previously_contacted"] = (df["pdays"] != -1).astype(int)
df["pdays"] = df["pdays"].replace(-1, 0)

# 2.5 Skewed numeric columns. So, log transform to reduce outlier effect.

# log1p = log(1 + x). It squashes big numbers closer together, so outliers don't dominate. (The +1 is so that 0 doesn't break the log.). log1p = shrink the very big numbers so all the numbers are more balanced.
for column in ["campaign", "previous", "pdays"]:
    df[column] = np.log1p(df[column])

# 2.6 One-hot encoding for categorical columns that have NO order (job, marital, month, day_of_week, contact, poutcome). This creates new columns for each category.

df = pd.get_dummies(df, columns=["job", "marital", "contact", "month", "poutcome"], dtype=int)

# Separate the CLUES (X) from the ANSWER (y)
X = df.drop(columns="y")                                        # X = all columns except y (the clues / inputs)
y = df["y"]                                                     # y = the answer we want to predict
print("Number of input features after encoding:", X.shape[1])   # number of columns = network inputs



# 3. SPLIT THE DATA (80% train / 20% test) AND SCALE

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% goes to the exam (test)
    stratify=y,          # keep the same yes/no ratio in both parts
    random_state=SEED)   # make the shuffle repeatable

# SCALING: shrink every column into the range 0 to 1.
# Why? So "age" (up to 90) doesn't overpower "loan" (only 0 or 1).
scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)   # fit = learn min/max of TRAIN data, transform = convert
X_test_s = scaler.transform(X_test)         # use the SAME conversion on test (do NOT learn from test!)
# "_s" in the names = "scaled"



# 4. HYPERPARAMETER TUNING (GRID SEARCH). Hyperparameters = settings you choose BEFORE training (how many neurons, how fast to learn, etc.) Grid search = automatically try ALL combinations and pick the best

# Use a smaller sample (8000 rows) of the training data, so tuning is faster.
# "_" means "I don't need this part, throw it away".
X_tune, _, y_tune, _ = train_test_split(
    X_train_s, y_train,
    train_size=min(8000, len(y_train) - 1),   # 8000 rows, or fewer if the data is smaller
    stratify=y_train, random_state=SEED)

# The options to try for each setting. Each combination will be tried, and the best one will be chosen.
param_grid = {
    "hidden_layer_sizes": [(10,), (25,), (50,), (32, 16)],  # (50,) = 1 layer of 50 neurons; (32,16) = 2 layers
    "activation": ["logistic", "tanh", "relu"],             # the maths function inside each neuron
    "learning_rate_init": [0.001, 0.01],                    # step size when learning (too big = overshoot)
    "batch_size": [64, 256],                                # rows studied before each weight update
    "alpha": [1e-4, 1e-2],                                  # penalty against memorising (1e-4 = 0.0001)
}
# Total combinations: 4 x 3 x 2 x 2 x 2 = 96

# The "template" network used for the search
base = MLPClassifier(
    solver="adam",          # the method used to update weights (popular and good)
    max_iter=150,           # at most 150 epochs
    tol=1e-4,               # smallest improvement that counts
    early_stopping=True,    # stop early if no more improvement
    n_iter_no_change=10,    # after 10 epochs with no improvement
    random_state=SEED)

# Set up the search
grid = GridSearchCV(
    base, param_grid,
    scoring="f1",   # judge each combination by F1 score (better than accuracy for imbalanced data)
    cv=3,           # 3-fold cross-validation: split into 3 parts, train on 2, test on 1, rotate 3 times
    n_jobs=-1,      # use all CPU cores (faster)
    verbose=1)      # show a little progress

t0 = time.time()                                # note the start time
grid.fit(X_tune, y_tune)                        # RUN THE SEARCH (this is the slow line: 96 x 3 = 288 trainings)
print(f"Tuning took {time.time() - t0:.0f}s")   # f"..{..}.." puts values inside text; :.0f = no decimals
print("Best params:", grid.best_params_, "| CV F1:", round(grid.best_score_, 3))

# Make a table of all results, sorted from best to worst, and save it for your report
tuning_table = (pd.DataFrame(grid.cv_results_)
                [["param_hidden_layer_sizes", "param_activation", "param_learning_rate_init",
                  "param_batch_size", "param_alpha", "mean_test_score"]]
                .sort_values("mean_test_score", ascending=False))         # False = highest first
tuning_table.to_csv(os.path.join(CSV_DIR, "tuning_results.csv"), index=False)    # save as a file (opens in Excel)
print(tuning_table.head(10).to_string(index=False))                       # show the top 10



# 5. TRAIN THE FINAL MODEL BPNN (backpropagation, epoch by epoch)

# 5.1 Split the training data again: 85% to learn, 15% for validation (mock exam), done BEFORE oversampling so duplicated rows can't leak into the validation set

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train_s, y_train, test_size=0.15, stratify=y_train, random_state=SEED)

# 5.2 Oversampling: duplicate the few "yes" rows until there are as many as "no" rows

fit_df = pd.DataFrame(X_fit)          # rebuild a table from the learning part
fit_df["y"] = y_fit.values            # attach the answers as a column called y
minority = fit_df[fit_df["y"] == 1]   # only the "yes" rows (few)
majority = fit_df[fit_df["y"] == 0]   # only the "no" rows (many)

minority_up = resample(
    minority,
    replace=True,                # allow picking the same row many times
    n_samples=len(majority),     # pick until we have as many as the "no" rows
    random_state=SEED)

# Stack both together and SHUFFLE (frac=1 = take 100% of rows in random order)
fit_bal = pd.concat([majority, minority_up]).sample(frac=1, random_state=SEED)
X_bal = fit_bal.drop(columns="y").values   # the clues, as plain numbers
y_bal = fit_bal["y"].values                # the answers

# 5.3 Training rules
bp = grid.best_params_   # the winning settings from tuning
MAX_EPOCHS = 300         # stopping rule 1: never train more than 300 rounds
PATIENCE = 15            # stopping rule 2: give up if no improvement for 15 rounds in a row
MIN_DELTA = 1e-4         # an improvement must be at least 0.0001 to count

# Create a fresh network using the best settings
model = MLPClassifier(
    hidden_layer_sizes=bp["hidden_layer_sizes"],
    activation=bp["activation"],
    learning_rate_init=bp["learning_rate_init"],
    batch_size=bp["batch_size"],
    alpha=bp["alpha"],
    solver="adam",
    random_state=SEED)

# Record-keeping
train_losses, val_losses = [], []             # empty lists to record the loss each epoch
best_val, best_model, wait = np.inf, None, 0  # best score so far (inf = infinity, so anything beats it), best saved model, and how long we've waited without improvement

# 5.4 THE TRAINING LOOP: repeat for epoch = 1, 2, 3, ... up to 300

for epoch in range(1, MAX_EPOCHS + 1):

    # ONE epoch of backpropagation (guess -> measure error -> adjust weights)
    model.partial_fit(X_bal, y_bal, classes=[0, 1])   # classes = the possible answers (0 or 1)

    # Record the training error
    train_losses.append(model.loss_)                  # .append() = add to the end of a list

    # Check the mock exam (validation): lower loss = better
    v_loss = log_loss(y_val, model.predict_proba(X_val))
    val_losses.append(v_loss)

    if v_loss < best_val - MIN_DELTA:
        # It improved! Save a photocopy of this model as the best one, reset the waiting counter
        best_val, best_model, wait = v_loss, copy.deepcopy(model), 0
    else:
        # No improvement. Add 1 to the waiting counter
        wait += 1
        if wait >= PATIENCE:   # waited 15 rounds with no improvement
            break              # EARLY STOPPING: leave the loop

# Go back to the best saved version (later epochs were getting worse = overfitting)
model = best_model
print(f"Stopped at epoch {epoch}; best model from epoch {epoch - wait} "
      f"(validation loss = {best_val:.4f})")



# 6. SAVE THE TRAINED MODEL

joblib.dump({"model": model, "scaler": scaler, "columns": list(X.columns)}, "bpnn_bank_model.joblib")
print("Model saved to bpnn_bank_model.joblib")


# 7. EVALUATE ON TRAINING AND TESTING DATA

#  "def" creates a FUNCTION = a reusable recipe.
# This one calculates all the scores for any model and any data.

def metrics(name, clf, Xs, ys):
    pred = clf.predict(Xs)                  # the model's yes/no answers (0 or 1)
    proba = clf.predict_proba(Xs)[:, 1]     # the model's probability of "yes"
    row = {
        "Set": name,
        "Accuracy": accuracy_score(ys, pred),                     # % of all answers that were correct
        "Precision": precision_score(ys, pred, zero_division=0),  # of those predicted "yes", how many were really yes?
        "Recall": recall_score(ys, pred),                         # of all real "yes", how many did we find?
        "F1": f1_score(ys, pred),                                 # balance of precision and recall
        "ROC-AUC": roc_auc_score(ys, proba),                      # how well yes/no are separated (0.5 = coin flip, 1.0 = perfect)
        "Error rate": 1 - accuracy_score(ys, pred)}               # % of answers that were wrong
    return row, pred, proba                                       # hand back the scores, the predictions and the probabilities

# Score on the data the model studied (training) and on the unseen exam (testing)

train_row, _, _ = metrics("Training", model, X_train_s, y_train)
test_row, test_pred, test_proba = metrics("Testing", model, X_test_s, y_test)

# If Training scores are MUCH higher than Testing scores -> the model is overfitting

results = pd.DataFrame([train_row, test_row]).round(4)
results.to_csv(os.path.join(CSV_DIR, "final_results.csv"), index=False)
print("\n", results.to_string(index=False))
print("\nClassification report (test):\n",
      classification_report(y_test, test_pred, target_names=["no", "yes"]))



# 8. COMPARE WITH OTHER MACHINE LEARNING MODELS (LOGISTIC REGRESSION AND RANDOM FOREST)

others = {
    # class_weight="balanced" = another way to handle imbalance:
    # mistakes on "yes" count more (instead of copying rows)
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    # Random Forest = 200 decision trees that vote together
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                            class_weight="balanced_subsample", random_state=SEED),
}

# Start the comparison list with the BPNN's test scores
# (the {...} part copies the scores but leaves out the "Set" label)
comp = [dict(Model="BPNN (MLP)", **{k: v for k, v in test_row.items() if k != "Set"})]

# For each other model: train it, score it on the same test set, add its row
for name, clf in others.items():
    clf.fit(X_train_s, y_train)                          # train
    r, _, _ = metrics(name, clf, X_test_s, y_test)       # score on the test set
    comp.append(dict(Model=name, **{k: v for k, v in r.items() if k != "Set"}))

comparison = pd.DataFrame(comp).round(4)
comparison.to_csv(os.path.join(CSV_DIR, "model_comparison.csv"), index=False)
print("\nModel comparison (test set):\n", comparison.to_string(index=False))



# 9. Plot the training and validation loss over epochs.

# Plot 1: Learning curve (how the error went down during training)

plt.figure(figsize=(6, 4))                          # blank canvas, 6 x 4 inches
plt.plot(train_losses, label="Training loss")       # line 1
plt.plot(val_losses, label="Validation loss")       # line 2
plt.axvline(epoch - wait - 1, color="grey", linestyle="--", label="Best epoch (model kept)")  # dashed line at best epoch
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("BPNN learning curve")   # ";" = several commands on one line
plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR, "loss_curve.png"), dpi=150); plt.close()

# Plot 2: Confusion matrix (a 2x2 grid of right and wrong guesses)

cm = confusion_matrix(y_test, test_pred)
ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(cmap="Blues", values_format="d")
plt.title("Confusion matrix (test set)"); plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "confusion_matrix.png"), dpi=150); plt.close()

# Plot 3: ROC curve (trade-off between catching real "yes" and false alarms)
# The closer the curve bows toward the top-left, the better.

fpr, tpr, _ = roc_curve(y_test, test_proba)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, test_proba):.3f}")
plt.plot([0, 1], [0, 1], "--", color="grey")        # grey diagonal = coin flip
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curve")
plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR, "roc_curve.png"), dpi=150); plt.close()

print("Saved: loss_curve.png, confusion_matrix.png, roc_curve.png, "
      "tuning_results.csv, final_results.csv, model_comparison.csv")






