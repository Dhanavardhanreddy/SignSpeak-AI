import os
import cv2
import csv
import mediapipe as mp
import numpy as np

# =========================================================
# CONFIGURATION
# =========================================================

DATASET_PATH = r"C:\Users\nihit\Downloads\Indian sign Language-Real-life Words\Indian sign Language-Real-life Words\New folder"

OUTPUT_FILE = "signspeak_landmarks_2hands.csv"

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# =========================================================
# MEDIAPIPE
# =========================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# =========================================================
# CSV HEADER
# =========================================================

header = ["label", "num_hands"]

# Hand 1
for i in range(21):
    header.extend([
        f"h1_x{i}",
        f"h1_y{i}",
        f"h1_z{i}"
    ])

# Hand 2
for i in range(21):
    header.extend([
        f"h2_x{i}",
        f"h2_y{i}",
        f"h2_z{i}"
    ])

# =========================================================
# STATISTICS
# =========================================================

total_images = 0
failed_images = 0

one_hand_images = 0
two_hand_images = 0

class_statistics = {}

# =========================================================
# HELPER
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
# PROCESS DATASET
# =========================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as csvfile:

    writer = csv.writer(csvfile)
    writer.writerow(header)

    class_names = sorted([
        folder
        for folder in os.listdir(DATASET_PATH)
        if os.path.isdir(
            os.path.join(DATASET_PATH, folder)
        )
    ])

    print()
    print("=" * 60)
    print(" SignSpeak AI - TWO HAND Landmark Extraction")
    print("=" * 60)

    print(f"\nClasses found: {len(class_names)}")

    for label in class_names:

        class_path = os.path.join(
            DATASET_PATH,
            label
        )

        class_total = 0
        class_failed = 0
        class_one = 0
        class_two = 0

        print(f"\nProcessing: {label}")

        for root, dirs, files in os.walk(class_path):

            for filename in files:

                if not filename.lower().endswith(
                    VALID_EXTENSIONS
                ):
                    continue

                image_path = os.path.join(
                    root,
                    filename
                )

                total_images += 1
                class_total += 1

                image = cv2.imread(image_path)

                if image is None:
                    failed_images += 1
                    class_failed += 1
                    continue

                rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                if not results.multi_hand_landmarks:

                    failed_images += 1
                    class_failed += 1
                    continue

                detected_hands = (
                    results.multi_hand_landmarks
                )

                # -----------------------------------------
                # Sort hands from LEFT TO RIGHT in image.
                #
                # This is more consistent for our dataset
                # than relying only on handedness labels.
                # -----------------------------------------

                detected_hands = sorted(
                    detected_hands,
                    key=lambda h:
                    h.landmark[0].x
                )

                num_hands = len(detected_hands)

                # -----------------------------------------
                # HAND 1
                # -----------------------------------------

                hand1 = hand_to_array(
                    detected_hands[0]
                )

                # -----------------------------------------
                # HAND 2
                # -----------------------------------------

                if num_hands >= 2:

                    hand2 = hand_to_array(
                        detected_hands[1]
                    )

                    two_hand_images += 1
                    class_two += 1

                else:

                    # Missing second hand
                    hand2 = np.zeros(
                        (21, 3),
                        dtype=np.float32
                    )

                    one_hand_images += 1
                    class_one += 1

                row = [
                    label,
                    min(num_hands, 2)
                ]

                row.extend(
                    hand1.flatten().tolist()
                )

                row.extend(
                    hand2.flatten().tolist()
                )

                writer.writerow(row)

        class_statistics[label] = {
            "total": class_total,
            "one": class_one,
            "two": class_two,
            "failed": class_failed
        }

        print(
            f"  Total: {class_total} | "
            f"1 hand: {class_one} | "
            f"2 hands: {class_two} | "
            f"Failed: {class_failed}"
        )

# =========================================================
# CLEANUP
# =========================================================

hands.close()

# =========================================================
# REPORT
# =========================================================

print()
print("=" * 70)
print(" TWO-HAND EXTRACTION COMPLETE")
print("=" * 70)

for label, stats in class_statistics.items():

    detected = (
        stats["one"] +
        stats["two"]
    )

    total = stats["total"]

    detection_rate = (
        detected / total * 100
        if total else 0
    )

    two_hand_rate = (
        stats["two"] / detected * 100
        if detected else 0
    )

    print(
        f"{label:15} "
        f"Detected {detected:4}/{total:4} | "
        f"1H {stats['one']:4} | "
        f"2H {stats['two']:4} | "
        f"2H rate {two_hand_rate:5.1f}%"
    )

print()
print("=" * 70)
print("OVERALL")
print("=" * 70)

detected_total = (
    one_hand_images +
    two_hand_images
)

print(f"Images processed     : {total_images}")
print(f"Detected             : {detected_total}")
print(f"One-hand samples     : {one_hand_images}")
print(f"Two-hand samples     : {two_hand_images}")
print(f"Failed               : {failed_images}")

if total_images:

    print(
        f"Detection rate       : "
        f"{detected_total / total_images * 100:.2f}%"
    )

if detected_total:

    print(
        f"Two-hand sample rate : "
        f"{two_hand_images / detected_total * 100:.2f}%"
    )

print()
print(f"Saved to: {OUTPUT_FILE}")