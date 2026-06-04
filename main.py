from ultralytics
import YOLO
import cv2
import numpy as np

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

results = model('walking.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    