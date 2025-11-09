from flask import Flask, request, send_from_directory, render_template_string, jsonify, Response
import os
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import time
from queue import Queue
import json
import requests
from os import getenv

app = Flask(__name__)
UPLOAD_FOLDER = "received_images"
PROCESSED_FOLDER = "processed_images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Global variables
latest_image = None
latest_processed_image = None
latest_detections = []
latest_ollama = None
model = None
command_queue = Queue()
video_capture = None

# Initialize YOLO model
def init_yolo():
    global model
    try:
        # Load a pretrained YOLO model (you can change this to yolov8n.pt, yolov8s.pt, etc.)
        model = YOLO('yolov8m.pt')
        # Comment out training for now since it's already trained
        # model.train(
        #     data='/kaggle/input/socket-roboflow-dataset/data.yaml',
        #     epochs=100,
        #     imgsz=640,
        #     batch=16,
        #     project='/kaggle/working/socket_project',
        #     name='yolov8m_socket',
        #     exist_ok=True
        # )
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

        # After detections are ready, query Ollama (LLM) to get suggested action
        try:
            threading.Thread(target=query_ollama, args=(detections,)).start()
        except Exception as e:
            print(f"Error starting Ollama thread: {e}")
        
        print(f"Processed image with {len(detections)} detections")
        return True
        
    except Exception as e:
        print(f"Error processing image with YOLO: {e}")
        return False


def query_ollama(detections):
    """Send a summary of detections to local Ollama and save its response to latest_ollama.

    This function attempts to call the Ollama HTTP API at localhost:11434. If the
    call fails, it creates a simple fallback suggestion based on the top detection.
    """
    global latest_ollama

    try:
        # Build a compact prompt summarizing detections
        if not detections:
            prompt = "No objects detected. What should the agent do? Give a short instruction."
        else:
            lines = [f"{d['label']} (conf={d['confidence']:.2f}) at {d['bbox']}" for d in detections[:10]]
            prompt = "Detected objects:\n" + "\n".join(lines) + "\n\nBased on these detections, in one short sentence tell the agent what to do next."

        ollama_model = getenv('OLLAMA_MODEL', 'llama2')
        url = getenv('OLLAMA_URL', 'http://localhost:11434/api/generate')

        payload = {
            'model': ollama_model,
            'prompt': prompt,
            'max_tokens': 128
        }

        # Try a JSON POST to Ollama's generate endpoint
        resp = requests.post(url, json=payload, timeout=5)
        if resp.status_code == 200:
            # Ollama may stream - try to parse JSON or plain text
            try:
                data = resp.json()
                # Common response formats vary; try to retrieve a sensible field
                if isinstance(data, dict):
                    # some Ollama setups return {'text': '...'} or {'result': '...'}
                    latest_ollama = data.get('text') or data.get('result') or json.dumps(data)
                else:
                    latest_ollama = str(data)
            except Exception:
                latest_ollama = resp.text.strip()
        else:
            latest_ollama = f"Ollama returned status {resp.status_code}: {resp.text[:200]}"

    except Exception as e:
        print(f"Error querying Ollama: {e}")
        # Fallback: simple heuristic suggestion
        if not detections:
            latest_ollama = "No objects detected — stand by or patrol."
        else:
            top = detections[0]
            latest_ollama = f"Detected {top['label']} (conf {top['confidence']:.2f}). Consider approaching or inspecting it."


@app.route("/get_command")
def get_command():
    """Endpoint for Raspberry Pi to get commands"""
    try:
        if not command_queue.empty():
            command = command_queue.get()
            return jsonify({"command": command})
        else:
            return jsonify({"command": "wait"})
    except Exception as e:
        print(f"Error in get_command: {e}")
        return jsonify({"command": "wait"})

@app.route("/send_command/<command>")
def send_command(command):
    """Endpoint to send commands to Raspberry Pi"""
    valid_commands = ['capture', 'wait', 'exit']
    if command in valid_commands:
        command_queue.put(command)
        return jsonify({"status": f"Command '{command}' sent to Raspberry Pi"})
    else:
        return jsonify({"error": f"Invalid command. Valid commands: {valid_commands}"}), 400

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
                .controls {
                    margin-bottom: 20px;
                }
                button {
                    background: #4CAF50;
                    border: none;
                    color: white;
                    padding: 10px 20px;
                    text-align: center;
                    text-decoration: none;
                    display: inline-block;
                    font-size: 16px;
                    margin: 4px 2px;
                    cursor: pointer;
                    border-radius: 4px;
                }
                button:hover {
                    background: #45a049;
                }
                button.exit {
                    background: #f44336;
                }
                button.exit:hover {
                    background: #da190b;
                }
            </style>
        </head>
        <body>
            <h2>Live Camera Feed with YOLO Detection</h2>
            
            <div class="controls">
                <button onclick="sendCommand('capture')">Capture Image</button>
                <button onclick="sendCommand('exit')" class="exit">Exit (Stop Pi)</button>
            </div>
            
            <div class="container">
                <div class="image-container">
                    <h3>Live Camera</h3>
                    <img id="liveCam" src="/video_feed" 
                         onerror="this.style.display='none'" 
                         style="display: block; max-width:640px; max-height:480px;">
                    <div style="margin-top:8px;">
                        <button onclick="captureFrame()">Capture Frame</button>
                    </div>
                </div>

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
                
                <div class="detections" style="min-width: 300px;">
                    <h3>Ollama's Suggestion</h3>
                    <div id="ollamaBox" style="white-space:pre-wrap; background:#2a2a2a; padding:10px; border-radius:6px;">
                        {% if ollama %}
                            {{ ollama }}
                        {% else %}
                            No suggestion yet
                        {% endif %}
                    </div>
                </div>
            </div>
            
            <script>
                function captureFrame() {
                    fetch('/capture_frame')
                        .then(r => r.json())
                        .then(d => {
                            console.log('capture_frame:', d);
                            setTimeout(updateImages, 1000);
                        }).catch(err => console.error('capture error', err));
                }
                function sendCommand(command) {
                    fetch('/send_command/' + command)
                        .then(response => response.json())
                        .then(data => {
                            console.log('Command response:', data);
                            if (command === 'capture') {
                                // Wait a bit for processing then update
                                setTimeout(updateImages, 1000);
                            }
                        })
                        .catch(error => console.error('Error sending command:', error));
                }
                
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

                        // Update Ollama suggestion
                        fetch('/ollama?rand=' + Math.random())
                            .then(r => r.json())
                            .then(d => {
                                const box = document.getElementById('ollamaBox');
                                box.textContent = d.ollama || 'No suggestion yet';
                            }).catch(()=>{});
                }
                
                // Update every 2 seconds to reduce load
                setInterval(updateImages, 2000);
                
                // Initial load
                updateImages();
            </script>
        </body>
        </html>
    ''', detections=latest_detections)


@app.route('/ollama')
def get_ollama():
    return jsonify({'ollama': latest_ollama})


def gen_frames():
    """Video streaming generator (MJPEG)."""
    global video_capture
    if video_capture is None:
        video_capture = cv2.VideoCapture(0)
    while True:
        success, frame = video_capture.read()
        if not success:
            time.sleep(0.1)
            continue
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/video_feed')
def video_feed():
    """MJPEG stream endpoint."""
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/capture_frame')
def capture_frame():
    """Capture one frame from the camera and process it like an uploaded image."""
    global video_capture, latest_image
    if video_capture is None:
        video_capture = cv2.VideoCapture(0)
    success, frame = video_capture.read()
    if not success:
        return jsonify({'error': 'failed to read from camera'}), 500

    filename = 'latest.jpg'
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    cv2.imwrite(filepath, frame)
    latest_image = filename
    # Process in background
    threading.Thread(target=process_image_with_yolo, args=(filepath,)).start()
    return jsonify({'status': 'captured'})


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
