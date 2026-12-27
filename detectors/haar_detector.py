
import cv2
import time
from pathlib import Path


class HaarFaceDetector:

    def __init__(self):
        # Locate the Haar model inside the project
        project_dir = Path(__file__).resolve().parents[1]
        model_path = project_dir / "models" / "haarcascade_frontalface_default.xml"

        # Load the pretrained Haar Cascade model
        self.detector = cv2.CascadeClassifier(str(model_path))

        if self.detector.empty():
            raise RuntimeError(f"Could not load Haar model: {model_path}")

        print("Haar Cascade detector initialized successfully!")

    def detect(self, frame):
        """
        Detect faces in a webcam frame.

        Returns:
            annotated_frame: Frame with face rectangles
            faces: Detected face coordinates
            processing_time: Detection time in milliseconds
        """

        start_time = time.perf_counter()

        # Convert the image to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Copy frame before drawing
        annotated_frame = frame.copy()

        # Draw rectangles around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        processing_time = (time.perf_counter() - start_time) * 1000

        return annotated_frame, faces, processing_time
