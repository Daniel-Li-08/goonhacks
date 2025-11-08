from flask import Flask, request, send_from_directory, render_template_string, jsonify
import os
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import time

app = Flask(__name__)
UPLOAD_FOLDER = "received_images"
PROCESSED_FOLDER = "processed_images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Global variables
latest_image = None
latest_processed_image = None
latest_detections = []
model = None

# Initialize YOLO model
def init_yolo():
    global model
    try:
        # Load a pretrained YOLO model (you can change this to yolov8n.pt, yolov8s.pt, etc.)
        model = YOLO('yolov8m.pt')
        model.train(
            data='/kaggle/input/socket-roboflow-dataset/data.yaml',
            epochs=100,
            imgsz=640,
            batch=16,
            project='/kaggle/working/socket_project',
            name='yolov8m_socket',
            exist_ok=True
        )
        print("YOLO model loaded successfully!")
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        # You can download the model manually or use torch.hub
        try:
            import torch
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        except Exception as e2:
            print(f"Failed to load backup model: {e2}")

# Process image with YOLO
def process_image_with_yolo(image_path):
    global latest_detections, latest_processed_image
    
    if model is None:
        print("YOLO model not loaded")
        return False
    
    try:
        # Read the image
        image = cv2.imread(image_path)
        if image is None:
            print("Could not read image")
            return False
        
        # Run YOLO detection
        results = model(image)
        
        # Extract detections
        detections = []
        if hasattr(results, 'xyxy'):  # YOLOv5/v8 format
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        label = model.names[cls] if hasattr(model, 'names') else str(cls)
                        
                        detections.append({
                            'label': label,
                            'confidence': float(conf),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'class_id': cls
                        })
        
        # Annotate image with detections
        annotated_image = results[0].plot() if hasattr(results[0], 'plot') else image
        
        # Save processed image
        processed_filename = "latest_processed.jpg"
        processed_path = os.path.join(PROCESSED_FOLDER, processed_filename)
        cv2.imwrite(processed_path, annotated_image)
        
        latest_processed_image = processed_filename
        latest_detections = detections
        
        print(f"Processed image with {len(detections)} detections")
        return True
        
    except Exception as e:
        print(f"Error processing image with YOLO: {e}")
        return False

@app.route("/upload", methods=["POST"])
def upload_image():
    global latest_image
    file = request.files.get("image")
    if not file:
        return "No image", 400

    filename = "latest.jpg"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    latest_image = filename
    
    # Process the image with YOLO in a separate thread to avoid blocking
    threading.Thread(target=process_image_with_yolo, args=(filepath,)).start()
    
    return "OK", 200

@app.route("/")
def index():
    if not latest_image:
        return "No image received yet."
    
    return render_template_string('''
        <html>
        <head>
            <title>Live Camera Feed with YOLO</title>
            <style>
                body {
                    background: black;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    justify-content: center;
                    height: 100vh;
                    margin: 0;
                    font-family: Arial, sans-serif;
                    color: white;
                }
                .container {
                    display: flex;
                    gap: 20px;
                    align-items: flex-start;
                }
                .image-container {
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                }
                img {
                    max-width: 640px;
                    max-height: 480px;
                    border-radius: 8px;
                    border: 2px solid #333;
                }
                .detections {
                    background: #1a1a1a;
                    padding: 15px;
                    border-radius: 8px;
                    min-width: 250px;
                    max-height: 480px;
                    overflow-y: auto;
                }
                .detection-item {
                    margin: 5px 0;
                    padding: 5px;
                    background: #2a2a2a;
                    border-radius: 4px;
                }
            </style>
        </head>
        <body>
            <h2>Live Camera Feed with YOLO Detection</h2>
            <div class="container">
                <div class="image-container">
                    <h3>Processed Image</h3>
                    <img id="processedImg" src="/processed" 
                         onerror="this.style.display='none'" 
                         style="display: block;">
                    <div id="noProcessed" style="display: none;">
                        No processed image available yet
                    </div>
                </div>
                
                <div class="detections">
                    <h3>Detections</h3>
                    <div id="detectionsList">
                        {% if detections %}
                            {% for det in detections %}
                            <div class="detection-item">
                                <strong>{{ det.label }}</strong> ({{ "%.2f"|format(det.confidence) }})<br>
                                BBox: {{ "%.1f, %.1f, %.1f, %.1f"|format(det.bbox[0], det.bbox[1], det.bbox[2], det.bbox[3]) }}
                            </div>
                            {% endfor %}
                        {% else %}
                            <div>No detections yet</div>
                        {% endif %}
                    </div>
                </div>
            </div>
            
            <script>
                function updateImages() {
                    const processedImg = document.getElementById('processedImg');
                    const noProcessed = document.getElementById('noProcessed');
                    
                    // Update processed image
                    processedImg.src = "/processed?rand=" + Math.random();
                    
                    // Update detections via AJAX
                    fetch('/detections?rand=' + Math.random())
                        .then(response => response.json())
                        .then(data => {
                            const detectionsList = document.getElementById('detectionsList');
                            if (data.detections && data.detections.length > 0) {
                                detectionsList.innerHTML = data.detections.map(det => 
                                    `<div class="detection-item">
                                        <strong>${det.label}</strong> (${det.confidence.toFixed(2)})<br>
                                        BBox: ${det.bbox[0].toFixed(1)}, ${det.bbox[1].toFixed(1)}, ${det.bbox[2].toFixed(1)}, ${det.bbox[3].toFixed(1)}
                                    </div>`
                                ).join('');
                            } else {
                                detectionsList.innerHTML = '<div>No detections</div>';
                            }
                        });
                }
                
                // Update every second
                setInterval(updateImages, 1000);
                
                // Initial load
                updateImages();
            </script>
        </body>
        </html>
    ''', detections=latest_detections)

@app.route("/latest")
def latest():
    if not latest_image:
        return "No image yet", 404
    return send_from_directory(UPLOAD_FOLDER, latest_image)

@app.route("/processed")
def processed():
    if not latest_processed_image:
        return "No processed image yet", 404
    return send_from_directory(PROCESSED_FOLDER, latest_processed_image)

@app.route("/detections")
def get_detections():
    return jsonify({"detections": latest_detections})

if __name__ == "__main__":
    # Initialize YOLO model when starting the server
    init_yolo()
    app.run(host="0.0.0.0", port=1909, debug=True)