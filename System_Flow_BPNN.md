# System Flow: How It Works

```
INPUT: bank_marketing.xlsx (45,211 clients, 16 columns + answer "y")
   |
   v
[1] LOAD DATA
    Read Excel file, check size and yes/no ratio
   |
   v
[2] PRE-PROCESSING
    Remove "duration"
    Text to numbers (0/1, ordered numbers, one-hot)
    Fix pdays, log-transform skewed columns
    --> 46 numeric inputs
   |
   v
[3] SPLIT AND SCALE
    80% training / 20% testing
    MinMax scaling (0 to 1)
   |
   v
[4] HYPERPARAMETER TUNING
    Grid search: 96 combinations x 3-fold CV
    --> best settings
   |
   v
[5] TRAIN BPNN
    Validation split --> Oversample "yes" --> Train epoch by epoch
    Early stopping --> keep best model
   |
   v
[6] SAVE MODEL
    bpnn_bank_model.joblib
   |
   v
[7] TEST
    Predict on 20% unseen data
    --> accuracy, precision, recall, F1, ROC-AUC, confusion matrix
   |
   v
[8] COMPARE MODELS
    BPNN vs Logistic Regression vs Random Forest
   |
   v
[9] PLOTS
    Learning curve, confusion matrix, ROC curve
   |
   v
OUTPUT: model file + Result_tables/ + Plot_images/
```

## What goes in and out of the network

```
Client info (46 numbers)  -->  [32 neurons]  -->  [16 neurons]  -->  Chance of "yes" (0 to 1)
                                                                          |
                                                          above 0.5 --> YES   else --> NO
```

## Training loop (Step 5)

```
Predict --> Measure error --> Backpropagate (adjust weights) --> Check validation loss
   ^                                                                    |
   |________________ repeat until early stopping ______________________|
```
