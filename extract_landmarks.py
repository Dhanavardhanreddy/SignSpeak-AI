import os
import cv2
import csv
import mediapipe as mp

# =========================
# CONFIGURATION
# =========================

DATASET_PATH = r"C:\Users\nihit\Downloads\Indian sign Language-Real-life Words\Indian sign Language-Real-life Words\New folder"

OUTPUT_FILE = "signspeak_landmarks.csv"

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

# =========================
# CSV HEADER
# =========================

header = ["label"]

for i in range(21):
    header.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

# =========================
# STATISTICS
# =========================

total_images = 0
detected_images = 0
failed_images = 0

class_statistics = {}

# =========================
# PROCESS DATASET
# =========================

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:

    writer = csv.writer(csvfile)
    writer.writerow(header)

    class_names = sorted([
        folder for folder in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, folder))
    ])

    print("\nSignSpeak AI - ISL Landmark Extraction")
    print("=" * 50)

    print(f"Classes found: {len(class_names)}")
    print(class_names)
    print()

    for label in class_names:

        class_path = os.path.join(DATASET_PATH, label)

        class_total = 0
        class_detected = 0
        class_failed = 0

        print(f"Processing: {label}")

        for root, dirs, files in os.walk(class_path):

            for filename in files:

                if not filename.lower().endswith(VALID_EXTENSIONS):
                    continue

                image_path = os.path.join(root, filename)

                total_images += 1
                class_total += 1

                image = cv2.imread(image_path)

                if image is None:
                    failed_images += 1
                    class_failed += 1
                    continue

                rgb_image = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb_image)

                if not results.multi_hand_landmarks:
                    failed_images += 1
                    class_failed += 1
                    continue

                landmarks = results.multi_hand_landmarks[0]

                row = [label]

                for landmark in landmarks.landmark:
                    row.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                writer.writerow(row)

                detected_images += 1
                class_detected += 1

        class_statistics[label] = (
            class_total,
            class_detected,
            class_failed
        )

        print(
            f"  Total: {class_total} | "
            f"Detected: {class_detected} | "
            f"Failed: {class_failed}"
        )

# =========================
# CLEANUP
# =========================

hands.close()

# =========================
# FINAL REPORT
# =========================

print("\n" + "=" * 50)
print("LANDMARK EXTRACTION COMPLETE")
print("=" * 50)

for label, stats in class_statistics.items():

    total, detected, failed = stats

    if total > 0:
        rate = (detected / total) * 100
    else:
        rate = 0

    print(
        f"{label:15} "
        f"{detected:4}/{total:4} "
        f"({rate:.1f}% detected)"
    )

print("\nOverall")

print(f"Images processed : {total_images}")
print(f"Hands detected   : {detected_images}")
print(f"Failed detection : {failed_images}")

if total_images > 0:

    detection_rate = (
        detected_images / total_images
    ) * 100

    print(
        f"Detection rate   : "
        f"{detection_rate:.2f}%"
    )

print(f"\nDataset saved to: {OUTPUT_FILE}")