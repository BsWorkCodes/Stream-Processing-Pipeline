# Stream Processor (Real-Time LPR)

A lightweight, real-time License Plate Recognition (LPR) pipeline designed for edge deployment. 

## Features
- **Vehicle Tracking:** YOLO26n + ByteTrack for stable ID assignment.
- **Trigger Line:** Directional line-crossing to prevent duplicate processing.
- **Pose Estimation:** YOLO26n-pose for 4-point license plate corner detection.
- **Perspective Correction:** OpenCV Homography to flatten plates before OCR.
- **OCR:** LPRNet (CTC loss) for fast, segmentation-free text recognition.
- **Live UI:** Interactive OpenCV window to dynamically adjust trigger lines, lanes, and view real-time stats.

## Installation

### Clone the repository:
```bash
git clone https://github.com/BsWorkCodes/Stream-Processing-Pipeline.git
cd Stream-Processing-Pipeline
```
Install the package and dependencies:

```bash
pip install -e .
```
Add your trained models to the weights/ folder:

- vehicle_best.pt

- plate_poser_best.pt

- lprnet_best.pt

- charset.txt

## Usage
Edit config.yaml to set your video source path and adjust the trigger line coordinates.

Run the pipeline:

```bash
stream-processor
```
## Live Controls
While the video stream is running, you can use these keyboard shortcuts:

- t: Draw a new trigger line (click 2 points).

- l: Draw lane dividers (click 2 points per line, press Enter to save).

- s: Manually save the current line/lane settings to config.yaml.

- q: Quit the stream.

## Configuration
All paths and thresholds are managed in config.yaml. The pipeline automatically resolves relative paths based on the config file's location, allowing you to point to any video file or folder on your system.