
import cv2

from detectors.haar_detector import HaarFaceDetector
from detectors.dlib_detector import DlibFaceDetector
from detectors.mediapipe_detector import MediaPipeFaceDetector


# ==================================================
# 1. INITIALIZE DETECTORS
# ==================================================

print("\nInitializing face detectors...\n")

detectors = {}

try:
    detectors["1"] = HaarFaceDetector()
    print("1 - Haar Cascade: Ready")

    detectors["2"] = DlibFaceDetector()
    print("2 - dlib HOG: Ready")

    detectors["3"] = MediaPipeFaceDetector()
    print("3 - MediaPipe: Ready")

except Exception as error:
    print(f"\nDetector initialization error: {error}")

    for detector in detectors.values():
        if hasattr(detector, "close"):
            detector.close()

    raise SystemExit


# ==================================================
# 2. SELECT INITIAL DETECTOR
# ==================================================

current_detector_key = "1"

detector_names = {
    "1": "Haar Cascade",
    "2": "dlib HOG",
    "3": "MediaPipe"
}

print("\n===================================")
print("       FACE DETECTION COMPARISON")
print("===================================")
print("Press 1: Haar Cascade")
print("Press 2: dlib HOG")
print("Press 3: MediaPipe")
print("Press Q: Exit")
print("===================================\n")


# ==================================================
# 3. OPEN WEBCAM
# ==================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")

    for detector in detectors.values():
        if hasattr(detector, "close"):
            detector.close()

    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Webcam started successfully!")


# ==================================================
# 4. MAIN LOOP
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Use the currently selected detector
        selected_detector = detectors[current_detector_key]

        # Run face detection
        annotated_frame, faces, processing_time = (
            selected_detector.detect(frame)
        )

        face_count = len(faces)

        # ==================================================
        # DISPLAY INFORMATION
        # ==================================================

        cv2.putText(
            annotated_frame,
            "FACE DETECTION COMPARISON",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Detector: {detector_names[current_detector_key]}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Faces detected: {face_count}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Processing time: {processing_time:.2f} ms",
            (10, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            "1: Haar | 2: dlib | 3: MediaPipe | Q: Exit",
            (10, annotated_frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1
        )

        cv2.imshow(
            "Face Detection Comparison",
            annotated_frame
        )

        # ==================================================
        # KEYBOARD CONTROLS
        # ==================================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):
            current_detector_key = "1"
            print("Switched to Haar Cascade")

        elif key == ord("2"):
            current_detector_key = "2"
            print("Switched to dlib HOG")

        elif key == ord("3"):
            current_detector_key = "3"
            print("Switched to MediaPipe")

        elif key == ord("q") or key == 27:
            break


# ==================================================
# 5. CLEANUP
# ==================================================

except Exception as error:

    print(f"Application error: {error}")

finally:

    camera.release()

    for detector in detectors.values():
        if hasattr(detector, "close"):
            detector.close()

    cv2.destroyAllWindows()

    print("\nAll detectors closed.")
    print("Application finished.")
