import pandas as pd
import numpy as np
import joblib
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================================================
# CONFIG
# =========================================================

DATASET_FILE = "signspeak_landmarks_2hands.csv"

TEST_SIZE = 0.20
RANDOM_STATE = 42

print("\n================================================")
print("       SignSpeak AI - TWO HAND MODEL V2")
print("================================================\n")

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(DATASET_FILE)

print(f"Samples : {len(df)}")
print(f"Classes : {df['label'].nunique()}")

print("\nClass distribution:")
print(df["label"].value_counts().sort_index())


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_sample(row):

    num_hands = int(row["num_hands"])

    # -----------------------------------------
    # Read hand landmarks
    # -----------------------------------------

    h1_values = []

    for i in range(21):
        h1_values.extend([
            row[f"h1_x{i}"],
            row[f"h1_y{i}"],
            row[f"h1_z{i}"]
        ])

    h2_values = []

    for i in range(21):
        h2_values.extend([
            row[f"h2_x{i}"],
            row[f"h2_y{i}"],
            row[f"h2_z{i}"]
        ])

    hand1 = np.array(
        h1_values,
        dtype=np.float32
    ).reshape(21, 3)

    hand2 = np.array(
        h2_values,
        dtype=np.float32
    ).reshape(21, 3)

    # -----------------------------------------
    # GLOBAL ORIGIN
    #
    # Use wrist of first hand as origin.
    #
    # IMPORTANT:
    # We do NOT independently center hand 2.
    # This preserves the relative position
    # between both hands.
    # -----------------------------------------

    origin = hand1[0].copy()

    hand1 = hand1 - origin

    if num_hands == 2:
        hand2 = hand2 - origin
    else:
        hand2 = np.zeros(
            (21, 3),
            dtype=np.float32
        )

    # -----------------------------------------
    # GLOBAL SCALE
    #
    # Scale based primarily on first hand.
    # -----------------------------------------

    distances = np.linalg.norm(
        hand1[:, :2],
        axis=1
    )

    scale = np.max(distances)

    if scale > 0:

        hand1 = hand1 / scale

        if num_hands == 2:
            hand2 = hand2 / scale

    # -----------------------------------------
    # OUTPUT
    # -----------------------------------------

    features = np.concatenate([
        hand1.flatten(),
        hand2.flatten(),
        [float(num_hands)]
    ])

    return features


print("\nNormalizing samples...")

X = np.array([
    normalize_sample(row)
    for _, row in df.iterrows()
])

y = df["label"].values

print(f"Feature matrix: {X.shape}")

# Expected:
# 63 + 63 + 1 = 127 features


# =========================================================
# TRAIN / TEST
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print()
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")


# =========================================================
# RANDOM FOREST V2
# =========================================================

print("\n================================================")
print("Training Random Forest V2...")
print("================================================")

start = time.time()

model = RandomForestClassifier(
    n_estimators=500,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    class_weight="balanced",
    max_features="sqrt"
)

model.fit(
    X_train,
    y_train
)

training_time = time.time() - start


# =========================================================
# EVALUATION
# =========================================================

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    f"\nV2 Accuracy: "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Training time: "
    f"{training_time:.2f} seconds"
)


# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("\n================================================")
print("CLASSIFICATION REPORT")
print("================================================\n")

print(
    classification_report(
        y_test,
        predictions,
        digits=4
    )
)


# =========================================================
# CONFUSION MATRIX
# =========================================================

labels = sorted(
    np.unique(y)
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    "confusion_matrix_2hands.csv"
)


# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(
    model,
    "signspeak_model_2hands.pkl"
)

joblib.dump(
    labels,
    "class_names_2hands.pkl"
)

model_info = {
    "version": "SignSpeak AI V2",
    "model": "Random Forest",
    "accuracy": accuracy,
    "classes": labels,
    "samples": len(df),
    "features": X.shape[1],
    "supports_two_hands": True
}

joblib.dump(
    model_info,
    "model_info_2hands.pkl"
)


# =========================================================
# FINISH
# =========================================================

print("\n================================================")
print("       SIGNSPEAK AI V2 TRAINING COMPLETE")
print("================================================")

print("\nSaved:")

print("signspeak_model_2hands.pkl")
print("class_names_2hands.pkl")
print("model_info_2hands.pkl")
print("confusion_matrix_2hands.csv")

print(
    f"\nFinal V2 Accuracy: "
    f"{accuracy * 100:.2f}%"
)