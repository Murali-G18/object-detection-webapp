from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
import numpy as np
import math
from collections import defaultdict
import time

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")  # Using nano version for better speed

# Object classes
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

# Pre-generate colors for all classes
class_colors = {i: tuple(np.random.randint(0, 255, 3).tolist()) for i in range(len(classNames))}

def get_dominant_color(img, x1, y1, x2, y2):
    """Optimized dominant color detection"""
    if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
        return "unknown"
    
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return "unknown"
    
    roi = cv2.resize(roi, (10, 10), interpolation=cv2.INTER_AREA)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_roi], [0], None, [8], [0, 180])
    dominant_hue = np.argmax(hist) * (180/8)
    
    if dominant_hue < 15 or dominant_hue > 165:
        return "red"
    elif dominant_hue < 25:
        return "orange"
    elif dominant_hue < 35:
        return "yellow"
    elif dominant_hue < 75:
        return "green"
    elif dominant_hue < 105:
        return "blue"
    elif dominant_hue < 135:
        return "purple"
    else:
        return "unknown"

def generate_frames():
    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)  # Use DSHOW for better compatibility on Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    object_counts = defaultdict(int)
    object_tracks = defaultdict(lambda: {'positions': [], 'timestamps': []})
    frame_count = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        frame_count += 1
        if frame_count % 2 == 0:  # Process every other frame
            results = model(frame, stream=True, conf=0.5, imgsz=320)
            
            current_frame_counts = defaultdict(int)
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    class_name = classNames[cls]
                    current_frame_counts[class_name] += 1
                    obj_id = f"{class_name}_{current_frame_counts[class_name]}"
                    
                    color = get_dominant_color(frame, x1, y1, x2, y2)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), class_colors[cls], 2)
                    label = f"{obj_id} {color}"
                    cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, class_colors[cls], 1)
                    
                    object_counts[class_name] += 1
        
        # Display counts on frame
        count_text = "Counts: " + ", ".join([f"{k}:{v}" for k, v in object_counts.items() if v > 0])
        cv2.putText(frame, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)