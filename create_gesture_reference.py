import os
import cv2
import math
import numpy as np

# ==========================================
# DATASET LOCATION
# ==========================================

DATASET_PATH = r"C:\Users\nihit\Downloads\Indian sign Language-Real-life Words\Indian sign Language-Real-life Words\New folder"

OUTPUT_FILE = "gesture_reference.jpg"

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
)

# ==========================================
# SETTINGS
# ==========================================

CELL_WIDTH = 300
CELL_HEIGHT = 280

IMAGE_WIDTH = 260
IMAGE_HEIGHT = 210

COLUMNS = 4

# ==========================================
# FIND IMAGE
# ==========================================

def find_images(folder):

    images = []

    for root, dirs, files in os.walk(folder):

        for filename in files:

            if filename.lower().endswith(VALID_EXTENSIONS):

                images.append(
                    os.path.join(root, filename)
                )

    return sorted(images)


# ==========================================
# GET CLASSES
# ==========================================

classes = sorted([
    name
    for name in os.listdir(DATASET_PATH)
    if os.path.isdir(
        os.path.join(DATASET_PATH, name)
    )
])

print(f"Found {len(classes)} classes.")

rows = math.ceil(
    len(classes) / COLUMNS
)

sheet_width = COLUMNS * CELL_WIDTH
sheet_height = rows * CELL_HEIGHT

# White background
sheet = np.ones(
    (sheet_height, sheet_width, 3),
    dtype=np.uint8
) * 255


# ==========================================
# CREATE SHEET
# ==========================================

for index, label in enumerate(classes):

    folder = os.path.join(
        DATASET_PATH,
        label
    )

    images = find_images(folder)

    if not images:

        print(
            f"No image found for {label}"
        )
        continue

    # Use an image around the middle instead
    # of always selecting the first image.
    image_path = images[len(images) // 2]

    image = cv2.imread(image_path)

    if image is None:

        print(
            f"Could not read {image_path}"
        )
        continue

    # ======================================
    # KEEP IMAGE ASPECT RATIO
    # ======================================

    h, w = image.shape[:2]

    scale = min(
        IMAGE_WIDTH / w,
        IMAGE_HEIGHT / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image,
        (new_w, new_h)
    )

    # ======================================
    # CELL POSITION
    # ======================================

    row = index // COLUMNS
    column = index % COLUMNS

    cell_x = column * CELL_WIDTH
    cell_y = row * CELL_HEIGHT

    image_x = (
        cell_x +
        (CELL_WIDTH - new_w) // 2
    )

    image_y = cell_y + 10

    sheet[
        image_y:image_y + new_h,
        image_x:image_x + new_w
    ] = resized

    # ======================================
    # LABEL
    # ======================================

    text = label.upper()

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = 0.7
    thickness = 2

    (text_width, text_height), _ = (
        cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )
    )

    text_x = (
        cell_x +
        (CELL_WIDTH - text_width) // 2
    )

    text_y = cell_y + 255

    cv2.putText(
        sheet,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA
    )

    # Cell border
    cv2.rectangle(
        sheet,
        (cell_x, cell_y),
        (
            cell_x + CELL_WIDTH - 1,
            cell_y + CELL_HEIGHT - 1
        ),
        (180, 180, 180),
        1
    )

    print(
        f"{label:15} -> "
        f"{os.path.basename(image_path)}"
    )


# ==========================================
# SAVE
# ==========================================

cv2.imwrite(
    OUTPUT_FILE,
    sheet
)

print()
print("====================================")
print("GESTURE REFERENCE CREATED")
print("====================================")

print(
    f"Saved as: {OUTPUT_FILE}"
)