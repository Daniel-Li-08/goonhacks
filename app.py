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
import logging
import tts

app = Flask(__name__)
UPLOAD_FOLDER = "received_images"
PROCESSED_FOLDER = "processed_images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Basic logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logging.getLogger('urllib3').setLevel(logging.WARNING)

# Global variables
latest_image = None
latest_processed_image = None
latest_detections = []
latest_ollama = None
latest_command = None
latest_target = None
model = None
command_queue = Queue()
video_capture = None
auto_capture_enabled = False
auto_capture_thread = None
# Hints thread
hint_thread = None
hint_stop_event = None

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
        logging.info("YOLO model loaded successfully!")
    except Exception as e:
        logging.exception(f"Error loading YOLO model: {e}")
        # You can download the model manually or use torch.hub
        try:
            import torch
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        except Exception as e2:
            logging.exception(f"Failed to load backup model: {e2}")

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
        
        # Extract detections (Ultralytics YOLOv8 returns a list of Results)
        detections = []
        for result in results:
            boxes = getattr(result, 'boxes', None)
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    label = model.names[cls] if hasattr(model, 'names') else str(cls)

                    detections.append({
                        'label': label,
                        'confidence': conf,
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'class_id': cls
                    })

        # Debug: print labels found
        try:
            labels_summary = {}
            for d in detections:
                labels_summary[d['label']] = labels_summary.get(d['label'], 0) + 1
            if labels_summary:
                print(f"Detections: {labels_summary}")
            else:
                print("Detections: none")
        except Exception:
            pass
        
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
        
        # Send movement commands based on person detection
        try:
            threading.Thread(target=send_movement_commands, args=(detections,)).start()
        except Exception as e:
            print(f"Error starting movement thread: {e}")

        # Optionally speak detections using local TTS (enable with ENABLE_TTS=1)
        try:
            if getenv('ENABLE_TTS', 'false').lower() in ('1', 'true', 'yes'):
                threading.Thread(target=tts.speak_detections, args=(detections,), daemon=True).start()
        except Exception as e:
            print(f"Error starting TTS thread: {e}")
        
        print(f"Processed image with {len(detections)} detections")
        return True
        
    except Exception as e:
        print(f"Error processing image with YOLO: {e}")
        return False


def query_ollama(detections):
    """Send a summary of detections to local Ollama and save its response to latest_ollama.
    
    Filters for only 'person' detections and finds the closest one.
    """
    global latest_ollama

    try:
        # Filter for only people
        people = [d for d in detections if d['label'].lower() == 'person']
        
        if not people:
            prompt = "No people detected. Give a SHORT command (5-10 words) what the robot should do."
        else:
            # Find closest person (largest bounding box area = closest to camera)
            def bbox_area(detection):
                bbox = detection['bbox']
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                return width * height
            
            closest_person = max(people, key=bbox_area)
            bbox = closest_person['bbox']
            
            # Calculate center position
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            
            # Determine direction relative to image center (assume 640x480 for now)
            img_center_x = 320
            
            if center_x < img_center_x - 50:
                direction = "on the left"
            elif center_x > img_center_x + 50:
                direction = "on the right"
            else:
                direction = "directly ahead"
            
            prompt = f"A person is detected {direction} at position ({int(center_x)}, {int(center_y)}) with confidence {closest_person['confidence']:.2f}. Give a SHORT action command (5-10 words) for the robot to approach this person."

        ollama_model = getenv('OLLAMA_MODEL', 'gemma3:12b')
        url = getenv('OLLAMA_URL', 'http://localhost:11434/api/generate')

        payload = {
            'model': ollama_model,
            'prompt': prompt,
            'stream': False
        }

        # Try a JSON POST to Ollama's generate endpoint
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            # Parse Ollama's response - it returns newline-delimited JSON
            response_text = ""
            for line in resp.text.strip().split('\n'):
                try:
                    data = json.loads(line)
                    if 'response' in data:
                        response_text += data['response']
                except:
                    pass
            
            latest_ollama = response_text.strip() if response_text else resp.text[:200]
        else:
            latest_ollama = f"Ollama error {resp.status_code}: {resp.text[:200]}"

    except Exception as e:
        print(f"Error querying Ollama: {e}")
        # Fallback: simple heuristic suggestion
        people = [d for d in detections if d['label'].lower() == 'person']
        if not people:
            latest_ollama = "No people detected. Stand by."
        else:
            closest = max(people, key=lambda d: (d['bbox'][2]-d['bbox'][0])*(d['bbox'][3]-d['bbox'][1]))
            latest_ollama = f"Move towards person detected with {closest['confidence']:.0%} confidence."


def send_movement_commands(detections):
    """Analyze person detections and send movement commands to robot.
    
    If multiple people detected, targets the one with largest bounding box (closest).
    Sends directional commands based on person's position in frame.
    """
    global latest_command, latest_target
    
    try:
        # Filter for only people
        people = [d for d in detections if d['label'].lower() in ('person','human')]  # allow 'human' variant
        
        if not people:
            # No people detected - stop/wait
            command_queue.put('wait')
            latest_command = 'wait'
            latest_target = 'No people detected'
            print("No people detected - sending WAIT command")
            return
        
        # Find person with largest bounding box (closest to camera)
        def bbox_area(detection):
            bbox = detection['bbox']
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            return width * height
        
        target_person = max(people, key=bbox_area)
        bbox = target_person['bbox']
        area = bbox_area(target_person)
        
        # Calculate center position
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        
        # Image dimensions (adjust if different)
        img_center_x = 320  # Assuming 640 width
        
        # Determine movement command based on position
        # Dead zone in center to avoid constant adjustments
        dead_zone = 80
        
        if center_x < img_center_x - dead_zone:
            command = 'turn_left'
            latest_target = f"Person on LEFT (size: {int(area)}px)"
            print(f"Person on LEFT (x={int(center_x)}) - sending TURN_LEFT command")
        elif center_x > img_center_x + dead_zone:
            command = 'turn_right'
            latest_target = f"Person on RIGHT (size: {int(area)}px)"
            print(f"Person on RIGHT (x={int(center_x)}) - sending TURN_RIGHT command")
        else:
            # Person is centered - move forward
            command = 'forward'
            latest_target = f"Person CENTERED (size: {int(area)}px)"
            print(f"Person CENTERED (x={int(center_x)}) - sending FORWARD command")
        
        latest_command = command
        command_queue.put(command)
        
    except Exception as e:
        print(f"Error in send_movement_commands: {e}")
        latest_command = 'error'
        latest_target = str(e)


def auto_capture_loop():
    """Continuously capture frames and process them for person tracking."""
    global auto_capture_enabled, video_capture, latest_image
    
    if video_capture is None:
        video_capture = cv2.VideoCapture(0)
    
    print("Auto-capture loop started")
    
    while auto_capture_enabled:
        try:
            success, frame = video_capture.read()
            if not success:
                time.sleep(0.1)
                continue
            
            # Save frame
            filename = 'latest.jpg'
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            cv2.imwrite(filepath, frame)
            latest_image = filename
            
            # Process the frame
            process_image_with_yolo(filepath)
            
            # Wait a bit before next capture (adjust for your needs)
            time.sleep(0.5)  # Process 2 frames per second
            
        except Exception as e:
            print(f"Error in auto_capture_loop: {e}")
            time.sleep(1)
    
    print("Auto-capture loop stopped")


@app.route('/auto_capture/start')
def auto_capture_start():
    """Start continuous auto-capture and processing."""
    global auto_capture_enabled, auto_capture_thread
    if not auto_capture_enabled:
        auto_capture_enabled = True
        if auto_capture_thread is None or not auto_capture_thread.is_alive():
            auto_capture_thread = threading.Thread(target=auto_capture_loop, daemon=True)
            auto_capture_thread.start()
    return jsonify({'auto_capture': True})


@app.route('/auto_capture/stop')
def auto_capture_stop():
    """Stop continuous auto-capture and processing."""
    global auto_capture_enabled
    auto_capture_enabled = False
    return jsonify({'auto_capture': False})


@app.route('/hints/start')
def hints_start():
    """Start periodic spoken hints (if TTS is enabled in the environment)."""
    global hint_thread, hint_stop_event
    if getenv('ENABLE_TTS', 'false').lower() not in ('1','true','yes'):
        return jsonify({'error': 'TTS not enabled (set ENABLE_TTS=1)'}), 400

    if hint_thread is not None and hint_thread.is_alive():
        return jsonify({'hints': 'already running'})

    hint_interval = int(getenv('HINT_INTERVAL', '300'))
    hint_stop_event = threading.Event()
    hint_thread = threading.Thread(target=tts.hint_loop, args=(hint_interval, hint_stop_event), daemon=True)
    hint_thread.start()
    return jsonify({'hints': f'started every {hint_interval} seconds'})


@app.route('/hints/stop')
def hints_stop():
    """Stop periodic spoken hints."""
    global hint_thread, hint_stop_event
    if hint_thread is None:
        return jsonify({'hints': 'not running'})
    try:
        hint_stop_event.set()
        hint_thread = None
        return jsonify({'hints': 'stopped'})
    except Exception as e:
        logging.exception('Error stopping hints')
        return jsonify({'error': str(e)}), 500


@app.route("/get_command")
def get_command():
    """Endpoint for Raspberry Pi to get commands"""
    try:
        if not command_queue.empty():
            command = command_queue.get()
            return jsonify({"command": command})
        else:
            # If no new command queued, return the latest decided command (sticky)
            if latest_command:
                return jsonify({"command": latest_command})
            return jsonify({"command": "wait"})
    except Exception as e:
        print(f"Error in get_command: {e}")
        return jsonify({"command": "wait"})

@app.route("/send_command/<command>")
def send_command(command):
    """Endpoint to send commands to Raspberry Pi"""
    valid_commands = ['capture', 'wait', 'exit', 'forward', 'turn_left', 'turn_right', 'stop']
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
                <button id="startTrackBtn" onclick="startTracking()">Start Tracking</button>
                <button id="stopTrackBtn" onclick="stopTracking()" style="display:none;">Stop Tracking</button>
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
                
                <div class="detections" style="min-width: 250px;">
                    <h3>Robot Status</h3>
                    <div id="statusBox" style="background:#2a2a2a; padding:10px; border-radius:6px;">
                        <div><strong>Last Command:</strong> <span id="lastCommand">-</span></div>
                        <div style="margin-top:8px;"><strong>Target:</strong> <span id="targetInfo">-</span></div>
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
                        
                        // Update robot status
                        fetch('/status?rand=' + Math.random())
                            .then(r => r.json())
                            .then(d => {
                                document.getElementById('lastCommand').textContent = d.command || '-';
                                document.getElementById('targetInfo').textContent = d.target || '-';
                            }).catch(()=>{});
                }
                
                // Update every 2 seconds to reduce load
                setInterval(updateImages, 2000);
                
                // Initial load
                updateImages();

                function startTracking(){
                    fetch('/auto_capture/start')
                        .then(r=>r.json())
                        .then(()=>{
                            document.getElementById('startTrackBtn').style.display='none';
                            document.getElementById('stopTrackBtn').style.display='inline-block';
                        });
                }
                function stopTracking(){
                    fetch('/auto_capture/stop')
                        .then(r=>r.json())
                        .then(()=>{
                            document.getElementById('startTrackBtn').style.display='inline-block';
                            document.getElementById('stopTrackBtn').style.display='none';
                        });
                }
            </script>
        </body>
        </html>
    ''', detections=latest_detections)


@app.route('/ollama')
def get_ollama():
    return jsonify({'ollama': latest_ollama})

@app.route('/status')
def get_status():
    return jsonify({
        'command': latest_command,
        'target': latest_target
    })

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


@app.route('/health')
def health():
    """Simple health endpoint reporting basic status."""
    try:
        return jsonify({
            'status': 'ok',
            'model_loaded': model is not None,
            'detections_cached': len(latest_detections) if latest_detections is not None else 0,
            'tts_enabled': getenv('ENABLE_TTS', 'false').lower() in ('1','true','yes')
        })
    except Exception as e:
        logging.exception('Health check error')
        return jsonify({'status': 'error', 'error': str(e)}), 500

if __name__ == "__main__":
    # Initialize YOLO model when starting the server
    init_yolo()
    # Optionally start periodic hinting via TTS
    try:
        if getenv('ENABLE_HINTS', 'false').lower() in ('1','true','yes'):
            hint_interval = int(getenv('HINT_INTERVAL', '300'))
            hint_stop_event = threading.Event()
            hint_thread = threading.Thread(target=tts.hint_loop, args=(hint_interval, hint_stop_event), daemon=True)
            hint_thread.start()
            logging.info(f"Started periodic hints every {hint_interval} seconds")
    except Exception as e:
        logging.exception(f"Failed to start hints thread: {e}")
    app.run(host="0.0.0.0", port=1909, debug=True)
