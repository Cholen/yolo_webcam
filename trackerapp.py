import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import openai
import os
import time

# Set your OpenAI API key here or via environment variable
openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    st.warning("⚠️ Please set your OPENAI_API_KEY environment variable!")

st.title("📸 YOLOv8 + SORT Tracker + OpenAI Q&A")

# Load YOLOv8 model (nano version for speed)
model = YOLO("yolov8n.pt")

# Initialize SORT tracker
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)

# Streamlit placeholder for video frames
frame_window = st.image([])

# Input box for user questions
user_question = st.text_input("Ask me something about the current view (e.g., 'What am I seeing?')")

# To keep track of current detected object labels with IDs
tracked_objects = {}

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    st.error("Cannot open webcam.")
    st.stop()

while True:
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to grab frame.")
        break

    # Run YOLOv8 inference
    results = model(frame)[0]

    # Extract detections: boxes (x1,y1,x2,y2), scores, class IDs
    boxes = results.boxes.xyxy.cpu().numpy() if results.boxes else np.empty((0,4))
    scores = results.boxes.conf.cpu().numpy() if results.boxes else np.empty((0,))
    class_ids = results.boxes.cls.cpu().numpy().astype(int) if results.boxes else np.empty((0,), dtype=int)

    # Prepare detections for SORT: [x1, y1, x2, y2, score]
    dets = np.hstack((boxes, scores[:, None]))

    # Update tracker with detections
    tracks = tracker.update(dets)

    # Clear tracked_objects for this frame
    tracked_objects.clear()

    # Draw tracking boxes & labels on frame
    for track in tracks:
        x1, y1, x2, y2, track_id = track.astype(int)
        # Find matching detection index (best IoU)
        # Simplify: assign class label by closest
