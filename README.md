# Exp 12 - Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  

## Program
```
import os
import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt

# --- I) Load Grayscale Image ---
matches = (
    glob.glob("[Pp]assport.*")
    + glob.glob(os.path.join("dipt", "[Pp]assport.*"))
    + glob.glob(os.path.join("**", "dipt", "[Pp]assport.*"), recursive=True)
)
if not matches:
    raise FileNotFoundError("Could not find 'Passport' image.")

# Flag 0 loads the image in grayscale
img = cv2.imread(matches[0], 0)

# --- II) Load Haar Cascade Classifiers ---
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# --- III) Define detect_face() ---
def detect_face(image):
    face_img = image.copy()
    face_rects = face_cascade.detectMultiScale(face_img, scaleFactor=1.2, minNeighbors=5)
    for (x, y, w, h) in face_rects:
        # White rectangle (255) with thickness 10
        cv2.rectangle(face_img, (x, y), (x + w, y + h), (255, 255, 255), 10)
    return face_img

# --- IV) Define detect_eyes() ---
def detect_eyes(image):
    eye_img = image.copy()
    eye_rects = eye_cascade.detectMultiScale(eye_img, scaleFactor=1.2, minNeighbors=5)
    for (x, y, w, h) in eye_rects:
        # White rectangle (255) with thickness 10
        cv2.rectangle(eye_img, (x, y), (x + w, y + h), (255, 255, 255), 10)
    return eye_img

# --- i) Extract ROI (Face Region) from Image ---
faces = face_cascade.detectMultiScale(img, scaleFactor=1.2, minNeighbors=5)
if len(faces) > 0:
    x, y, w, h = faces[0]
    roi = img[y : y + h, x : x + w]
else:
    roi = img[50:250, 50:250]  # Fallback slice if no face detected

# --- ii) & iii) Perform Face and Eye Detection on Static Image ---
face_detected_img = detect_face(img)
eye_detected_img = detect_eyes(img)

# --- V) Display All Results using Matplotlib with cmap='gray' ---
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(img, cmap="gray")
axes[0].set_title("Original Grayscale")

axes[1].imshow(roi, cmap="gray")
axes[1].set_title("Extracted Face ROI")

axes[2].imshow(face_detected_img, cmap="gray")
axes[2].set_title("Face Detection")

axes[3].imshow(eye_detected_img, cmap="gray")
axes[3].set_title("Eye Detection")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
```
```
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces on the frame and add a text label
    faces = face_cascade.detectMultiScale(frame, scaleFactor=1.2, minNeighbors=5)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 10)
        cv2.putText(
            frame,
            "Face",
            (x, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

    cv2.imshow("Real-Time Face Detection (Press ESC to Exit)", frame)

    # Exit when ESC key (ASCII 27) is pressed
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
```

## Output
<img width="1086" height="343" alt="image" src="https://github.com/user-attachments/assets/9a65c895-050b-45c6-b324-c98f3c73b573" />
<img width="787" height="627" alt="Screenshot 2026-12-03 192114" src="https://github.com/user-attachments/assets/2d1587ba-b00c-46dc-b0b2-3bd331202709" />

## Result
Thus, the program has been executed successfully.
