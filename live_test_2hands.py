import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque, Counter

# =========================================================
# LOAD MODEL
# =========================================================

MODEL_FILE = "signspeak_model_2hands.pkl"

model = joblib.load(MODEL_FILE)

print("SignSpeak AI V2 loaded.")

# =========================================================
# MEDIAPIPE
# =========================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =========================================================
# SETTINGS
# =========================================================

CONFIDENCE_THRESHOLD = 0.30

SMOOTHING_FRAMES = 8

history = deque(
    maxlen=SMOOTHING_FRAMES
)


# =========================================================
# CONVERT HAND TO ARRAY
# =========================================================

def hand_to_array(hand):

    return np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand.landmark
        ],
        dtype=np.float32
    )


# =========================================================
# NORMALIZATION
#
# MUST MATCH train_model_2hands.py
# =========================================================

def normalize_hands(detected_hands):

    # Sort exactly like dataset extraction
    detected_hands = sorted(
        detected_hands,
        key=lambda h: h.landmark[0].x
    )

    num_hands = min(
        len(detected_hands),
        2
    )

    # --------------------------
    # HAND 1
    # --------------------------

    hand1 = hand_to_array(
        detected_hands[0]
    )

    # --------------------------
    # HAND 2
    # --------------------------

    if num_hands == 2:

        hand2 = hand_to_array(
            detected_hands[1]
        )

    else:

        hand2 = np.zeros(
            (21, 3),
            dtype=np.float32
        )

    # --------------------------
    # GLOBAL ORIGIN
    # --------------------------

    origin = hand1[0].copy()

    hand1 = hand1 - origin

    if num_hands == 2:
        hand2 = hand2 - origin

    # --------------------------
    # SCALE
    # --------------------------

    distances = np.linalg.norm(
        hand1[:, :2],
        axis=1
    )

    scale = np.max(distances)

    if scale > 0:

        hand1 = hand1 / scale

        if num_hands == 2:
            hand2 = hand2 / scale

    # --------------------------
    # 127 FEATURES
    # --------------------------

    features = np.concatenate([
        hand1.flatten(),
        hand2.flatten(),
        [float(num_hands)]
    ])

    return features, num_hands


# =========================================================
# CAMERA
# =========================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Camera unavailable.")
    exit()

print()
print("=======================================")
print("     SignSpeak AI V2 - LIVE TEST")
print("=======================================")

print("Supports ONE and TWO hand gestures.")
print("Press Q to quit.")
print()


# =========================================================
# LIVE LOOP
# =========================================================

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(
        frame,
        1
    )

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    label = "NO HAND"
    confidence = 0.0
    hand_count = 0

    if results.multi_hand_landmarks:

        # Draw EVERY detected hand

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        # -------------------------------------
        # PREPARE FEATURES
        # -------------------------------------

        features, hand_count = normalize_hands(
            results.multi_hand_landmarks
        )

        features = features.reshape(
            1,
            -1
        )

        # -------------------------------------
        # AI PREDICTION
        # -------------------------------------

        prediction = model.predict(
            features
        )[0]

        probabilities = model.predict_proba(
            features
        )[0]

        confidence = float(
            np.max(probabilities)
        )

        print(
            f"Hands: {hand_count} | "
            f"Prediction: {prediction:12} | "
            f"Confidence: {confidence * 100:.2f}%"
        )

        # -------------------------------------
        # STABILIZATION
        # -------------------------------------

        if confidence >= CONFIDENCE_THRESHOLD:

            history.append(
                prediction
            )

            stable = Counter(
                history
            ).most_common(1)[0][0]

            label = stable

        else:

            label = "UNCERTAIN"
            history.clear()

    else:

        history.clear()

    # =====================================================
    # UI
    # =====================================================

    cv2.rectangle(
        frame,
        (10, 10),
        (600, 125),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Sign: {label.upper()}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence * 100:.1f}%",
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Hands detected: {hand_count}",
        (25, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "SignSpeak AI V2",
        frame
    )

    if (
        cv2.waitKey(1) & 0xFF
        == ord("q")
    ):
        break


# =========================================================
# CLEANUP
# =========================================================

camera.release()
hands.close()

cv2.destroyAllWindows()

print("\nSignSpeak AI V2 stopped.")