
import cv2
import mediapipe as mp
import time

from pathlib import Path


class MediaPipeFaceDetector:

    def __init__(self):

        project_dir = Path(__file__).resolve().parents[1]

        model_path = (
            project_dir / "models" / "blaze_face_short_range.tflite"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}"
            )

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_detection_confidence=0.5,
            min_suppression_threshold=0.3
        )

        self.detector = (
            mp.tasks.vision.FaceDetector.create_from_options(options)
        )

        self.previous_timestamp_ms = -1

        print("MediaPipe initialized successfully!")

    def detect(self, frame):

        start_time = time.perf_counter()

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # MediaPipe VIDEO mode requires increasing timestamps
        timestamp_ms = max(
            time.monotonic_ns() // 1_000_000,
            self.previous_timestamp_ms + 1
        )

        self.previous_timestamp_ms = timestamp_ms

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        annotated_frame = frame.copy()
        faces = []

        frame_height, frame_width = frame.shape[:2]

        for detection in result.detections:

            bbox = detection.bounding_box

            x = bbox.origin_x
            y = bbox.origin_y
            w = bbox.width
            h = bbox.height

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame_width, x + w)
            y2 = min(frame_height, y + h)

            if x2 <= x1 or y2 <= y1:
                continue

            faces.append((x1, y1, x2 - x1, y2 - y1))

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 165, 255),
                2
            )

            confidence = detection.categories[0].score

            cv2.putText(
                annotated_frame,
                f"Confidence: {confidence:.2f}",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 165, 255),
                2
            )

        processing_time = (
            time.perf_counter() - start_time
        ) * 1000

        return annotated_frame, faces, processing_time

    def close(self):
        self.detector.close()
