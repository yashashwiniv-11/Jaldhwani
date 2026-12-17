# JalDhwani AI — Explainable Multi-Task Acoustic Water Pipeline Leak Detection

End-to-end, edge-ready acoustic diagnostic system that detects and classifies underground water pipeline leaks from hydrophone sensor recordings using Log-Mel Spectrograms, Multi-Task MobileNetV3-Small, Grad-CAM explainability, and ONNX Runtime CPU inference.

## Key Features
- **Signal Conditioning:** 8 kHz to 16 kHz resampling, 50 Hz–2,000 Hz 4th-order Butterworth bandpass filtering, and 128x128 Log-Mel Spectrogram extraction.
- **Leak-Free Evaluation:** Recording-level GroupShuffleSplit (6,320 train / 1,376 val / 1,376 test frames).
- **Multi-Task MobileNetV3-Small:** Dual-head classifier for 5 pipe fault types and 4 flow regimes.
- **Noise-Robustness Stress Test:** Interactive SNR injection (+20 dB, +10 dB, 0 dB urban traffic rumble + 50 Hz hum) on a Flask dashboard.

## Model Benchmark Results
| Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Size | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1D-2D Baseline CNN | 10.76% | 3.72% | 10.76% | 5.33% | 44.48% | 0.09 MB | 6.57 ms |
| ResNet-18 (2D-CNN) | 81.83% | 83.23% | 81.83% | 81.70% | 96.10% | 42.70 MB | 25.04 ms |
| **Multi-Task MobileNetV3-Small** | **75.07%** | **81.35%** | **75.07%** | **75.63%** | **92.31%** | **4.12 MB (ONNX)** | **8.55 ms** |

## Quick Start
1. Activate virtual environment: env\Scripts\activate
2. Install dependencies: pip install -r requirements.txt
3. Run dashboard: python app.py and open [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Dataset
Dataset of Leak Simulations in Experimental Testbed Water Distribution System (Aghashahi et al., Mendeley Data, DOI: 10.17632/tbrnp6vrnj.1).

## Dashboard & Diagnostic Previews

| Circumferential Crack Detection | Orifice Leak Detection |
| :---: | :---: |
| ![Circumferential Crack](static/circumferential_crack.png) | ![Orifice Leak](static/orifice_leak.png) |

| Gasket Leak Detection | Normal Baseline (No Leak) |
| :---: | :---: |
| ![Gasket Leak](static/gasket_leak.png) | ![No Leak](static/no_leak.png) |

| Signal Waveform, Log-Mel Spectrogram & Spectral Saliency |
| :---: |
| ![Spectrogram and Saliency](static/no_leak_spectrogram.png) |

## System Architecture

![JalDhwani Architecture](static/architecture.png)

## System Architecture

![JalDhwani Architecture](static/architecture.png)
