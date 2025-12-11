# ===================================== IMPORTS =====================================
import os
import cv2
import numpy as np
from ultralytics import YOLO


# ===================================== CLASSES =====================================
class YOLOInference:
    def __init__(self, model_path: str='yolov9c.pt') -> None:
        """
        Initialize YOLO inference class
        
        Args:
            model_path (str): Path to the YOLO model file
        """
        self.model = YOLO(model_path)
        self.names = self.model.names

    def draw_boxes(self, image: np.ndarray, boxes) -> np.ndarray:
        """
        Draw bounding boxes and labels on the image
        
        Args:
            image: OpenCV image
            boxes: YOLO detection boxes
            
        Returns:
            image: Image with drawn boxes
        """
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{self.names[cls_id]} {conf:.2f}"

            # Draw rectangle and text
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        return image
    
    def process_image(self, image: np.ndarray) -> np.ndarray:
        """
        Process image with YOLO inference
        
        Args:
            image (str): Input image
        
        Returns:
            image: Image with bounding boxes drawn
        """
        # Run inference
        results: list = self.model(image)
        
        # Get the first result
        result = results[0]
        boxes = result.boxes
        
        # Draw boxes and labels
        image = self.draw_boxes(image, boxes)

        return image
