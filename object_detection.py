# ============================================================
# YOLOv8 Real-Time Object Detection with Confidence Scores
# ============================================================
# This program uses your webcam to detect objects in real time.
# It draws a box around each object and shows what it is
# along with a confidence score (how sure the model is).
# Press 'q' to quit the program.
# ============================================================

import cv2                        # OpenCV: used to access webcam and display video
from ultralytics import YOLO      # Ultralytics: provides the YOLOv8 model

# ── Step 1: Load the YOLOv8 model ──────────────────────────
# 'yolov8n.pt' is the nano (smallest/fastest) version of YOLOv8.
# It can detect 80 common object types like person, car, dog, etc.
model = YOLO('yolov8m.pt')

# ── Step 2: Open the webcam ─────────────────────────────────
# VideoCapture(0) opens your default webcam (0 = first camera).
# Change to (1) if you have multiple cameras.
cap = cv2.VideoCapture(0)

# Check if the webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam. Check your camera connection.")
    exit()

print("Webcam opened successfully. Press 'q' to quit.")

# ── Step 3: Start the detection loop ────────────────────────
# This loop reads one frame at a time from the webcam,
# runs detection on it, and displays the result.
while True:

    # Read a single frame from the webcam
    # ret = True if the frame was read successfully
    # frame = the actual image (as a NumPy array)
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame from webcam.")
        break

    # ── Step 4: Run YOLOv8 on the current frame ─────────────
    # The model processes the frame and returns detection results.
    # conf=0.4 means: only show detections with 40%+ confidence.
    # Lower this value (e.g. 0.2) to detect more, raise it (e.g. 0.7)
    # to only show high-confidence detections.
    results = model(frame, conf=0.2)

    # ── Step 5: Draw boxes and confidence scores ─────────────
    # Loop through each detected object in this frame
    for result in results:
        for box in result.boxes:

            # Get the corner coordinates of the bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Get the confidence score (0.0 to 1.0) and convert to %
            confidence = float(box.conf[0])
            confidence_pct = round(confidence * 100, 1)

            # Get the class ID and look up the object name
            class_id = int(box.cls[0])
            object_name = model.names[class_id]

            # Build the label text, e.g. "car 91.3%"
            label = f"{object_name} {confidence_pct}%"

            # Choose a color for the box: green shading based on confidence
            # Higher confidence = brighter green
            green = int(confidence * 255)
            color = (0, green, 255 - green)

            # Draw the bounding box rectangle on the frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw a filled rectangle behind the label text (for readability)
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame,
                          (x1, y1 - label_size[1] - 10),
                          (x1 + label_size[0], y1),
                          color, -1)  # -1 fills the rectangle

            # Write the label text on top of the filled rectangle
            cv2.putText(frame, label,
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)  # White text

    # ── Step 6: Show a header on the frame ───────────────────
    # Display total number of objects detected in this frame
    total_objects = sum(len(r.boxes) for r in results)
    header = f"Objects Detected: {total_objects}"
    cv2.putText(frame, header,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    # ── Step 7: Display the frame ────────────────────────────
    cv2.imshow("YOLOv8 Object Detection", frame)

    # ── Step 8: Check if user pressed 'q' to quit ────────────
    # waitKey(1) waits 1ms between frames — keeps the video smooth
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Quitting...")
        break

# ── Step 9: Clean up ─────────────────────────────────────────
# Release the webcam and close the display window properly
cap.release()
cv2.destroyAllWindows()
print("Done.")