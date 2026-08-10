import pandas as pd
import numpy as np
import joblib
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# CONFIG
# ==========================================

DATASET_FILE = "signspeak_landmarks.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

print("\n==========================================")
print("       SignSpeak AI - Model Training")
print("==========================================\n")

# ==========================================
# LOAD DATASET
# ==========================================

print("Loading landmark dataset...")

df = pd.read_csv(DATASET_FILE)

print(f"Samples loaded : {len(df)}")
print(f"Classes        : {df['label'].nunique()}")

print("\nClass distribution:")
print(df["label"].value_counts().sort_index())

# ==========================================
# NORMALIZE LANDMARKS
# ==========================================

print("\nNormalizing hand landmarks...")


def normalize_landmarks(row):

    # 63 values:
    # x0,y0,z0 ... x20,y20,z20

    points = np.array(row, dtype=np.float32).reshape(21, 3)

    # --------------------------------------
    # 1. Translation normalization
    # Wrist landmark (0) becomes origin
    # --------------------------------------

    wrist = points[0].copy()

    points = points - wrist

    # --------------------------------------
    # 2. Scale normalization
    #
    # Find maximum 2D distance from wrist.
    # Makes different hand/image sizes
    # comparable.
    # --------------------------------------

    distances = np.linalg.norm(points[:, :2], axis=1)

    scale = np.max(distances)

    if scale > 0:
        points = points / scale

    return points.flatten()


feature_columns = [
    column for column in df.columns
    if column != "label"
]

normalized_features = []

for index, row in df[feature_columns].iterrows():

    normalized = normalize_landmarks(
        row.values
    )

    normalized_features.append(normalized)

X = np.array(normalized_features)

y = df["label"].values

print(f"Feature matrix : {X.shape}")

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nDataset split:")
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# ==========================================
# RANDOM FOREST
# ==========================================

print("\n==========================================")
print("Training Random Forest...")
print("==========================================")

start = time.time()

rf_model = RandomForestClassifier(
    n_estimators=400,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

rf_time = time.time() - start

print(
    f"\nRandom Forest Accuracy: "
    f"{rf_accuracy * 100:.2f}%"
)

print(
    f"Training + evaluation time: "
    f"{rf_time:.2f} seconds"
)

# ==========================================
# SVM
# ==========================================

print("\n==========================================")
print("Training SVM...")
print("==========================================")

start = time.time()

svm_model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "svm",
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    )
])

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

svm_accuracy = accuracy_score(
    y_test,
    svm_predictions
)

svm_time = time.time() - start

print(
    f"\nSVM Accuracy: "
    f"{svm_accuracy * 100:.2f}%"
)

print(
    f"Training + evaluation time: "
    f"{svm_time:.2f} seconds"
)

# ==========================================
# SELECT BEST MODEL
# ==========================================

print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

print(
    f"Random Forest : "
    f"{rf_accuracy * 100:.2f}%"
)

print(
    f"SVM           : "
    f"{svm_accuracy * 100:.2f}%"
)

if svm_accuracy > rf_accuracy:

    best_model = svm_model
    best_predictions = svm_predictions
    best_accuracy = svm_accuracy
    best_name = "SVM"

else:

    best_model = rf_model
    best_predictions = rf_predictions
    best_accuracy = rf_accuracy
    best_name = "Random Forest"

print(
    f"\nBest model: {best_name}"
)

print(
    f"Accuracy  : "
    f"{best_accuracy * 100:.2f}%"
)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================\n")

print(
    classification_report(
        y_test,
        best_predictions,
        digits=4
    )
)

# ==========================================
# CONFUSION MATRIX
# ==========================================

labels = sorted(np.unique(y))

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    "confusion_matrix.csv"
)

# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(
    best_model,
    "signspeak_model.pkl"
)

joblib.dump(
    labels,
    "class_names.pkl"
)

# Save model information

model_info = {
    "model": best_name,
    "accuracy": best_accuracy,
    "classes": labels,
    "samples": len(df),
    "features": X.shape[1]
}

joblib.dump(
    model_info,
    "model_info.pkl"
)

print("\n==========================================")
print("TRAINING COMPLETE")
print("==========================================")

print("\nSaved files:")

print("signspeak_model.pkl")
print("class_names.pkl")
print("model_info.pkl")
print("confusion_matrix.csv")

print(
    f"\nFinal model: {best_name}"
)

print(
    f"Final accuracy: "
    f"{best_accuracy * 100:.2f}%"
)