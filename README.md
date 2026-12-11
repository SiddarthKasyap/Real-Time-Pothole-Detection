# Real-Time Pothole Detection and Driver Alert System

Real-time edge AI-based pothole detection using Raspberry Pi 5, YOLOv11n and NCNN for road safety applications.

## Overview

An edge AI-based road hazard detection prototype developed using Raspberry Pi 5 and YOLOv11n. The system detects potholes through real-time video processing and integrates ultrasonic sensing, visual alerts and audible warnings.

The project explores low-cost, on-device intelligent transportation systems without requiring continuous cloud connectivity.

## Key Features

- Real-time pothole detection using YOLOv11n.
- On-device inference using NCNN.
- Adaptive low-light enhancement using CLAHE and gamma correction.
- Texture-based false-positive filtering using Laplacian variance.
- Multi-frame detection confirmation through temporal voting.
- Experimental camera and ultrasonic sensor fusion.
- LCD and buzzer-based driver alerts.
- CSV-based detection logging.

## Hardware Components

| Component | Purpose |
|---|---|
| Raspberry Pi 5 (8 GB) | Edge processing |
| USB webcam | Real-time image acquisition |
| HC-SR04 | Experimental distance sensing |
| 16×2 I2C LCD | Visual alerts |
| Buzzer | Audible warnings |

## Software and Technologies

- Python
- OpenCV
- Ultralytics YOLOv11n
- NCNN
- NumPy
- lgpio
- RPLCD
- Google Colab
- Raspberry Pi OS

## System Architecture

![System Architecture](docs/figure1_system_block_diagram.svg)

## Detection Pipeline

![Software Pipeline](docs/figure4_software_pipeline_flowchart_compact.svg)

The system acquires video frames, applies adaptive image enhancement, performs object detection and filters candidate detections using texture analysis and temporal voting. Confirmed detections are used to generate driver alerts.

## Dataset and Model Training

The YOLOv11n model was trained using a pre-annotated pothole dataset from Roboflow Universe. The trained model was subsequently exported to NCNN for edge deployment.

[Dataset Source](https://universe.roboflow.com/yolo-2khre/pothole-sl4sr/dataset/1)

Dataset license: CC BY 4.0, as recorded in the dataset configuration.

The original complete training logs are unavailable. Consequently, unverified training metrics are not reported in this repository.

## Hardware Prototype

![Prototype](images/DEMO%20SETUP.png)

## Detection Results

![Detection Output](images/OUTPUT.jpeg)

![Real-World Detection](images/results%20on%20real%20pothole.jpeg)

## LCD Alert

![LCD Output](images/LCD%20OUTPUT.png)

## Installation

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Enable the I2C interface on the Raspberry Pi and configure the GPIO connections according to the hardware setup.

## Execution

Run the detection script from the repository root:

```bash
python src/pothole_yolo.py --model models/best_ncnn_model --source usb0 --thresh 0.60 --resolution 640x480
```

The application also supports image and video inputs, configurable confidence thresholds, headless execution and CSV logging.

## Limitations

- Detection reliability depends on lighting conditions, camera positioning and road surface characteristics.
- Ultrasonic sensor integration requires further calibration and validation.
- Distance and time-to-pothole estimates use experimental calibration values and assumed vehicle speed.
- Complete original training records are unavailable.
- The archived implementation has not been recently retested on the target hardware.

This prototype is intended for academic research and demonstration, not safety-critical vehicle deployment.

## Research Contribution

A camera-based approach derived from this project was accepted for presentation at IEEE MAPCON 2026. The research implementation excludes the experimental ultrasonic sensing component.

## Future Improvements

- Improved detection under adverse weather conditions.
- Reliable distance estimation and sensor calibration.
- Expanded real-world validation.
- Integration with automotive communication systems.
- Further edge inference optimization.

## Acknowledgements

Developed as an undergraduate minor project at BVRIT Narsapur.
