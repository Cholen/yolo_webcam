import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np

st.title("🖥️ YOLOv8 Webcam Object Detection")

# Load YOLOv8 model (use a small model for speed)
model = YOLO("yolov8n.pt")

# Create a placeholder for webcam frames
frame_placeholder = st.image([])

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    st.error("Cannot open webcam.")
    st.stop()

while True:
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to read frame from webcam.")
        break

    # Run detection
    results = model(frame)[0]

    # Draw bounding boxes and labels
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        cls = int(box.cls[0])
        label = model.names[cls]

        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Put label + confidence
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Convert BGR to RGB for Streamlit display
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb)

