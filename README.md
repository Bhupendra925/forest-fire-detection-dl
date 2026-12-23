# 🔥 Forest Fire Detection using Deep Learning

A deep learning image classification model that detects whether an image contains **fire** or **no fire**, built with TensorFlow/Keras using **MobileNetV2 transfer learning**. The goal is early detection of forest fires to reduce damage.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bhupendra925/forest-fire-detection-dl/blob/main/forest_fire_detection.ipynb)

## Dataset
- **Source:** [The Wildfire Dataset (Kaggle)](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset)
- **Classes:** `fire`, `nofire`
- **Size:** about 2,700 images

| Split | fire | nofire | Total |
|-------|------|--------|-------|
| Train | 730  | 1157   | 1887  |
| Val   | 156  | 246    | 402   |
| Test  | 159  | 251    | 410   |

The dataset is slightly imbalanced (about 61% nofire), so class weights are used during training.

## Model
- **Base:** MobileNetV2 pretrained on ImageNet (frozen, only the classification head is trained)
- **Architecture:** Input (224x224x3) → Data Augmentation → Rescaling → MobileNetV2 → GlobalAveragePooling2D → Dropout(0.3) → Dense(2, softmax)
- **Augmentation:** RandomFlip, RandomRotation, RandomZoom, RandomContrast
- **Loss / Optimizer:** categorical cross-entropy / Adam (learning rate 1e-3)
- **Regularization:** Dropout, EarlyStopping, ReduceLROnPlateau, class weights

## Results
Evaluated on the held-out test set (410 images).

| Metric | Value |
|--------|-------|
| Test accuracy | 87.07% |
| Test loss | 0.3106 |

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| fire | 0.83 | 0.84 | 0.83 | 159 |
| nofire | 0.90 | 0.89 | 0.89 | 251 |

**Confusion matrix:** 134 fire images correctly detected, 25 fire images missed, 28 false alarms, 223 nofire images correctly classified.

Recall on the `fire` class is the most important metric here, because missing a real fire is worse than a false alarm. The model catches about 84% of the fire images (134 of 159) and wrongly flags 28 of 251 nofire images as fire. Class weights give more importance to the fire class. Missing about 16% of fires is the main weakness. Next improvements: more diverse hard negatives (sunsets, clouds, haze), fine-tuning more layers, and decision threshold tuning.

### Visualizations
![Sample Images](sample_images.png)

![Training Curves](training_curves.png)

![Confusion Matrix](confusion_matrix.png)

## Project structure
```
forest-fire-detection-dl/
├── forest_fire_detection.ipynb
├── requirements.txt
├── README.md
├── sample_images.png
├── training_curves.png
└── confusion_matrix.png
```

## How to run
1. Open `forest_fire_detection.ipynb` in Google Colab (use the badge above).
2. Set `Runtime → Change runtime type → T4 GPU`.
3. Run all cells. The dataset is downloaded automatically with `kagglehub`.

Or locally:
```bash
pip install -r requirements.txt
jupyter notebook forest_fire_detection.ipynb
```

## Tech stack
Python, TensorFlow/Keras, NumPy, Matplotlib, scikit-learn, KaggleHub, Google Colab

## Limitations
- The dataset is small (about 2,700 images), so the model may not generalize to all forests, seasons and camera angles.
- The model misses about 16% of fire images (25 of 159 in the test set) and wrongly flags about 11% of nofire images as fire (28 of 251).
- It can confuse smoke, clouds or sunset with fire, and small or distant fires are hard to detect.
- It is an image classifier only. It does not locate the fire, and it has not been deployed or tested on live video yet.

## Future work (planned, not implemented yet)
- Convert the model to TensorFlow Lite and run it on a live camera/drone feed
- Use YOLO for object detection to locate the fire
- Add Grad-CAM to explain predictions
- Build an **agentic alert system**: an LLM agent that uses this detector as a tool, checks weather and location through APIs, re-checks low-confidence frames, and sends alerts to the forest department

## Acknowledgements
- Dataset: [The Wildfire Dataset](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset) by elmadafri on Kaggle
- TensorFlow/Keras and the MobileNetV2 pretrained weights (ImageNet)
- AI tools were used to assist with writing and debugging the code. Training and evaluation were run by me.

## Author
**[Your Name]**
- LinkedIn: [your LinkedIn profile link]
- Email: [your email]
- GitHub: https://github.com/Bhupendra925
