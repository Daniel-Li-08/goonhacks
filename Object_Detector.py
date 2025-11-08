import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

class BasicYOLODetector:
    def __init__(self, model_name='yolov8n.pt'):
        """
        Initialize YOLO detector
        Available models: yolov8n.pt (nano), yolov8s.pt (small), 
                         yolov8m.pt (medium), yolov8l.pt (large)
        """
        self.model = YOLO(model_name)
        print(f"Loaded YOLO model: {model_name}")
    
    def detect_image(self, image_path, confidence_threshold=0.5):
        """
        Detect objects in an image
        """
        # Run inference
        results = self.model(image_path, conf=confidence_threshold)
        
        # Get the first result (since we're processing one image)
        result = results[0]
        
        # Extract detection information
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Get confidence score
                confidence = box.conf[0].cpu().numpy()
                
                # Get class ID and name
                class_id = int(box.cls[0].cpu().numpy())
                class_name = self.model.names[class_id]
                
                detections.append({
                    'class': class_name,
                    'class_id': class_id,
                    'confidence': float(confidence),
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                })
        
        return detections, result
    
    def display_results(self, image_path, detections, result):
        """
        Display the detection results
        """
        # Plot using matplotlib
        plt.figure(figsize=(12, 8))
        
        # Show the annotated image from YOLO
        annotated_image = result.plot()
        annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        plt.imshow(annotated_image_rgb)
        plt.axis('off')
        plt.title('YOLO Object Detection Results')
        plt.show()
        
        # Print detection details
        print("\n" + "="*50)
        print("DETECTION RESULTS:")
        print("="*50)
        for i, detection in enumerate(detections, 1):
            print(f"{i}. {detection['class']}: {detection['confidence']:.2%}")
            print(f"   Bounding Box: {[int(x) for x in detection['bbox']]}")
        print("="*50)
    
    def save_result(self, result, save_path='detection_result.jpg'):
        """
        Save the detection result
        """
        # Save the annotated image
        annotated_image = result.plot()
        cv2.imwrite(save_path, annotated_image)
        print(f"Result saved as: {save_path}")

# Example usage
def detect():
    print("Detected")
    # Initialize detector
    detector = BasicYOLODetector('yolov8n.pt')  # Using nano model for speed
    
    # Detect objects in image
    image_path = './received_images/latest.jpg'  # Replace with your image path
    
    try:
        # Perform detection
        detections, result = detector.detect_image(image_path, confidence_threshold=0.25)
        
        # Display results
        detector.display_results(image_path, detections, result)
        
        # Save result
        detector.save_result(result, './received_images/latest.jpg')
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the image path is correct!")

