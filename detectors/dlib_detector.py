
import cv2
import dlib
import time


class DlibFaceDetector:

    def __init__(self):
        # Initialize dlib's pretrained HOG face detector
        self.detector = dlib.get_frontal_face_detector()

        print("dlib HOG detector initialized successfully!")

    def detect(self, frame):
        """
        Detect faces using dlib HOG.

        Returns:
            annotated_frame: Frame with face rectangles
            faces: Detected face coordinates
            processing_time: Detection time in milliseconds
        """

        start_time = time.perf_counter()

        # Convert OpenCV BGR image to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run dlib face detection
        detections, scores, weights = self.detector.run(
            rgb,
            0,
            0.0
        )

        annotated_frame = frame.copy()
        faces = []

        # Draw rectangles around detected faces
        for detection in detections:

            x1 = detection.left()
            y1 = detection.top()
            x2 = detection.right()
            y2 = detection.bottom()

            # Keep coordinates inside the image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            faces.append((x1, y1, x2 - x1, y2 - y1))

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

        processing_time = (time.perf_counter() - start_time) * 1000

        return annotated_frame, faces, processing_time
