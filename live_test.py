import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque, Counter

# ==========================================
# LOAD TRAINED AI MODEL
# ==========================================

model = joblib.load("signspeak_model.pkl")

print("SignSpeak AI model loaded successfully.")

# ==========================================
# MEDIAPIPE
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ==========================================
# SETTINGS
# ==========================================

CONFIDENCE_THRESHOLD = 0.30
SMOOTHING_FRAMES = 8

prediction_history = deque(maxlen=SMOOTHING_FRAMES)


# ==========================================
# LANDMARK NORMALIZATION
# Must match train_model.py EXACTLY
# ==========================================

def normalize_landmarks(hand_landmarks):

    points = np.array(
        [
            [lm.x, lm.y, lm.z]
            for lm in hand_landmarks.landmark
        ],
        dtype=np.float32
    )

    # Wrist becomes origin
    wrist = points[0].copy()
    points = points - wrist

    # Normalize hand size
    distances = np.linalg.norm(
        points[:, :2],
        axis=1
    )

    scale = np.max(distances)

    if scale > 0:
        points = points / scale

    return points.flatten()


# ==========================================
# CAMERA
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print()
print("======================================")
print("       SignSpeak AI - LIVE TEST")
print("======================================")
print()
print("Show an ISL sign to the camera.")
print("Press Q to quit.")
print()


# ==========================================
# LIVE LOOP
# ==========================================

while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read camera frame.")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    display_label = "No hand detected"
    display_confidence = 0.0

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        # Draw landmarks
        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        # Convert hand to same 63 features used for training
        features = normalize_landmarks(hand)

        features = features.reshape(1, -1)

        # ==================================
        # AI PREDICTION
        # ==================================

        prediction = model.predict(features)[0]

        probabilities = model.predict_proba(features)[0]

        confidence = float(
            np.max(probabilities)
        )
        print(
    f"Prediction: {prediction:12} "
    f"Confidence: {confidence * 100:.2f}%"
)

        if confidence >= CONFIDENCE_THRESHOLD:

            prediction_history.append(prediction)

            # Majority vote over recent frames
            stable_prediction = Counter(
                prediction_history
            ).most_common(1)[0][0]

            display_label = stable_prediction
            display_confidence = confidence

        else:

            display_label = "Uncertain"
            prediction_history.clear()

    else:

        prediction_history.clear()

    # ======================================
    # DISPLAY
    # ======================================

    cv2.rectangle(
        frame,
        (10, 10),
        (500, 100),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Sign: {display_label.upper()}",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {display_confidence * 100:.1f}%",
        (25, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "SignSpeak AI - Live Recognition",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================

camera.release()
hands.close()
cv2.destroyAllWindows()

print("SignSpeak AI stopped.")