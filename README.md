# 🔥 Forest Fire Detection using Deep Learning

A deep learning image classification model that detects whether an image contains **fire** or **no fire**, built with TensorFlow/Keras using **MobileNetV2 transfer learning**. The goal is early detection of forest fires to reduce damage.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/forest-fire-detection-dl/blob/main/forest_fire_detection.ipynb)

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
- **Base:** MobileNetV2 pretrained on ImageNet (frozen first, then last 30 layers fine-tuned)
- **Architecture:** Input (224x224x3) → Data Augmentation → Rescaling → MobileNetV2 → GlobalAveragePooling2D → Dropout(0.3) → Dense(2, softmax)
- **Augmentation:** RandomFlip, RandomRotation, RandomZoom, RandomContrast
- **Loss / Optimizer:** categorical cross-entropy / Adam (1e-3, then 1e-5 for fine-tuning)
- **Regularization:** Dropout, EarlyStopping, ReduceLROnPlateau, class weights

## Results
Evaluated on the held-out test set (410 images).

| Metric | Value |
|--------|-------|
| Test accuracy | 87.80% |

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| fire | 0.79 | 0.92 | 0.85 | 159 |
| nofire | 0.95 | 0.85 | 0.89 | 251 |

**Confusion matrix:** 147 fire images correctly detected, 12 fire images missed, 38 false alarms, 213 nofire images correctly classified.

Recall on the `fire` class is the most important metric here, because missing a real fire is worse than a false alarm. The model catches about 92% of the fire images (147 of 159), at the cost of more false alarms (38 of 251 nofire images were flagged as fire). Class weights give more importance to the fire class, which helps recall. Next improvements: more diverse hard negatives (sunsets, clouds, haze), more fine-tuning, and decision threshold tuning.

### Visualizations
![Sample Images](images/sample_images.png)

![Training Curves](images/training_curves.png)

![Confusion Matrix](images/confusion_matrix.png)

## Project structure
```
forest-fire-detection-dl/
├── forest_fire_detection.ipynb
├── requirements.txt
├── README.md
└── images/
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
- The model misses about 8% of fire images (12 of 159 in the test set) and wrongly flags about 15% of nofire images as fire (38 of 251).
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
**Bhupendra Vishwakarma**
- LinkedIn: [https://www.linkedin.com/in/bhupendra-vishwakarmaa]
- Email: [bhupendravi925@gmail.com]

