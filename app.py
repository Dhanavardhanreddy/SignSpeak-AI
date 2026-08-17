from flask import Flask, render_template, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
import joblib
import base64

app = Flask(__name__)

# Keep OpenCV from competing with MediaPipe for CPU threads on every request.
cv2.setNumThreads(1)

# =========================================================
# LOAD MODEL
# =========================================================

print("Loading SignSpeak AI V2 model...")

model = joblib.load("signspeak_model_2hands.pkl")

print("Model loaded successfully.")


# =========================================================
# MEDIAPIPE
# =========================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# =========================================================
# HEALTHCARE MESSAGES
# =========================================================

MESSAGE_MAP = {
    "afraid": "I am feeling afraid.",
    "agree": "Yes, I agree.",
    "assistance": "I need assistance, please.",
    "bad": "I am not feeling well.",
    "become": "Become.",
    "college": "College.",
    "doctor": "I need a doctor, please.",
    "from": "From.",
    "pain": "I am in pain.",
    "pray": "I would like to pray.",
    "secondary": "Secondary.",
    "skin": "I have a problem with my skin.",
    "small": "A small amount.",
    "specific": "Specific.",
    "stand": "I want to stand up.",
    "today": "Today.",
    "warn": "Something is wrong. Please check.",
    "which": "Which?",
    "work": "Work.",
    "you": "You."
}


# =========================================================
# HAND LANDMARK CONVERSION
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
# =========================================================

def normalize_hands(detected_hands):

    # Sort hands left -> right
    detected_hands = sorted(
        detected_hands,
        key=lambda h: h.landmark[0].x
    )

    num_hands = min(len(detected_hands), 2)

    # Hand 1
    hand1 = hand_to_array(
        detected_hands[0]
    )

    # Hand 2
    if num_hands == 2:
        hand2 = hand_to_array(
            detected_hands[1]
        )
    else:
        hand2 = np.zeros(
            (21, 3),
            dtype=np.float32
        )

    # Use first wrist as global origin
    origin = hand1[0].copy()

    hand1 = hand1 - origin

    if num_hands == 2:
        hand2 = hand2 - origin

    # Scale
    distances = np.linalg.norm(
        hand1[:, :2],
        axis=1
    )

    scale = np.max(distances)

    if scale > 0:

        hand1 = hand1 / scale

        if num_hands == 2:
            hand2 = hand2 / scale

    # 63 + 63 + 1 = 127 features
    features = np.concatenate(
        [
            hand1.flatten(),
            hand2.flatten(),
            [float(num_hands)]
        ]
    )

    return features, num_hands


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/")
def home():
    return render_template("index.html")


# =========================================================
# PREDICTION API
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({
                "success": False,
                "error": "No image received"
            })

        # -------------------------------------------------
        # Decode browser image
        # -------------------------------------------------

        image_data = data["image"]

        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(
            image_data
        )

        np_array = np.frombuffer(
            image_bytes,
            np.uint8
        )

        frame = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({
                "success": False,
                "error": "Invalid image"
            })

        # Mirror like live_test_2hands.py
        frame = cv2.flip(frame, 1)

        # BGR -> RGB
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # -------------------------------------------------
        # MediaPipe
        # -------------------------------------------------

        results = hands.process(rgb)

        landmarks_output = []

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                hand_points = []

                for landmark in hand_landmarks.landmark:

                    hand_points.append({
                        "x": landmark.x,
                        "y": landmark.y
                    })

                landmarks_output.append(
                    hand_points
                )

        if not results.multi_hand_landmarks:

            return jsonify({
                "success": True,
                "detected": False,
                "label": "No Hand",
                "confidence": 0,
                "hands": 0,
                "message": "",
                "landmarks": []
            })

        # -------------------------------------------------
        # Build model features
        # -------------------------------------------------

        features, hand_count = normalize_hands(
            results.multi_hand_landmarks
        )

        features = features.reshape(1, -1)

        # Safety check
        if features.shape[1] != 127:
            raise ValueError(
                f"Expected 127 features, got {features.shape[1]}"
            )

        # -------------------------------------------------
        # AI prediction
        # -------------------------------------------------

        probabilities = model.predict_proba(
            features
        )[0]

        best_index = int(np.argmax(probabilities))
        prediction = model.classes_[best_index]
        confidence = float(probabilities[best_index])

        message = MESSAGE_MAP.get(
            prediction,
            prediction
        )

        return jsonify({
            "success": True,
            "detected": True,
            "label": prediction,
            "confidence": round(
                confidence * 100,
                2
            ),
            "hands": hand_count,
            "message": message,
            "landmarks": landmarks_output
        })

    except Exception as error:

        print("Prediction error:", error)

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    print()
    print("==========================================")
    print("             SignSpeak AI V2")
    print(" Healthcare Communication Assistant")
    print("==========================================")
    print()
    print("AI Model : READY")
    print("MediaPipe: READY")
    print()
    print("Open: http://127.0.0.1:5000")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        threaded=True
    )
