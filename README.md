\# Face Detection Algorithms Comparison



A real-time face detection project that compares three different face detection algorithms using a webcam.



The application allows users to switch between detection algorithms while the camera is running, making it easy to observe and compare their behavior and processing performance.



\## Detection Algorithms



| Algorithm | Description |

|---|---|

| Haar Cascade | Traditional face detection using OpenCV's cascade classifier. |

| Dlib HOG | Face detection using Histogram of Oriented Gradients (HOG). |

| MediaPipe | Face detection using Google's MediaPipe framework and BlazeFace model. |



\## Features



\- Real-time face detection using a webcam.

\- Three detection algorithms in one application.

\- Switch between algorithms without restarting the program.

\- Display the number of detected faces.

\- Measure processing time in milliseconds.

\- Display detected faces using bounding boxes.

\- Display confidence scores for MediaPipe detections.



\## Controls



| Key | Action |

|---|---|

| 1 | Switch to Haar Cascade |

| 2 | Switch to Dlib HOG |

| 3 | Switch to MediaPipe |

| Q or ESC | Exit the application |



\## Project Structure



```text

face\_detection\_comparisson/

├── main.py

├── detectors/

│   ├── \_\_init\_\_.py

│   ├── haar\_detector.py

│   ├── dlib\_detector.py

│   └── mediapipe\_detector.py

├── models/

│   ├── haarcascade\_frontalface\_default.xml

│   └── blaze\_face\_short\_range.tflite

├── requirements.txt

└── .gitignore

```



\## Requirements



\- Python 3.12

\- OpenCV

\- NumPy

\- Dlib

\- MediaPipe



\## Installation



1\. Clone the repository:



```bash

git clone https://github.com/YOUR-USERNAME/face-detection-algorithms-comparison.git

cd face-detection-algorithms-comparison

```



2\. Create a virtual environment:



```bash

py -3.12 -m venv .venv

```



3\. Activate it:



```bash

.venv\\Scripts\\activate

```



4\. Install dependencies:



```bash

pip install -r requirements.txt

```



5\. Run the application:



```bash

python main.py

```



\## Project Goal



The goal of this project is to explore and compare different face detection approaches in a real-time environment, focusing on their detection behavior and processing time.

