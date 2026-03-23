# Smart Parking Space Classification System

This project is a machine learning-based computer vision system designed to classify the occupancy of parking spaces. It extracts features from parking lot surveillance footage using image processing techniques and evaluates the performance of multiple traditional machine learning classifiers (KNN, Random Forest, AdaBoost) in a real-world scenario.

## Key Features
* **Image Processing Pipeline:** Utilizes OpenCV for grayscale conversion and dimensionality reduction (resizing to 36x16), effectively minimizing computational overhead while retaining key spatial features.
* **Multi-Model Evaluation:** Implements and fine-tunes three classic classifiers, exploring the impact of hyperparameter tuning on parking space detection accuracy.
* **Real-time Visual Inference:** Applies Perspective Transform to handle camera angles and dynamically annotates parking space status on video frames.

## Tech Stack
* **Programming Language:** Python
* **Computer Vision:** OpenCV
* **Machine Learning:** Scikit-learn (Random Forest, AdaBoost, KNN)
* **Data Handling & Visualization:** Matplotlib, NumPy

## Experiments & Results
The models were trained and tested on a dataset of 600 samples (300 Car / 300 Non-car). The complete performance comparison across different hyperparameters is detailed below:

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Hyperparameter (n)</th>
      <th>Accuracy</th>
      <th>Trend / Observation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3" align="center"><strong>Random Forest</strong></td>
      <td align="center">50</td>
      <td align="center"><strong>97.33%</strong></td>
      <td>Model converges quickly; highly stable.</td>
    </tr>
    <tr>
      <td align="center">100</td>
      <td align="center"><strong>97.33%</strong></td>
      <td>Reaches optimal performance threshold.</td>
    </tr>
    <tr>
      <td align="center">200</td>
      <td align="center"><strong>97.33%</strong></td>
      <td>No further gain; 50 estimators are sufficient.</td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><strong>AdaBoost</strong></td>
      <td align="center">50</td>
      <td align="center">95.17%</td>
      <td>Baseline performance for ensemble learning.</td>
    </tr>
    <tr>
      <td align="center">100</td>
      <td align="center">95.67%</td>
      <td>Accuracy improves as weak learners increase.</td>
    </tr>
    <tr>
      <td align="center">200</td>
      <td align="center">96.67%</td>
      <td>Shows a clear positive learning curve.</td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><strong>KNN</strong></td>
      <td align="center">3</td>
      <td align="center">86.33%</td>
      <td>Best performance among KNN tests.</td>
    </tr>
    <tr>
      <td align="center">5</td>
      <td align="center">84.33%</td>
      <td>Accuracy drops as n increases (noise interference).</td>
    </tr>
    <tr>
      <td align="center">7</td>
      <td align="center">82.50%</td>
      <td>Dimensionality curse impacts distance metrics.</td>
    </tr>
  </tbody>
</table>

### Confusion Matrix Analysis
To understand the model behaviors, we compare the best-performing model (Random Forest) against the baseline (KNN):

<div style="display: flex; justify-content: space-between;">

<table style="width: 48%;">
  <thead>
    <tr>
      <th colspan="3" align="center">: Random Forest (n=100)</th>
    </tr>
    <tr>
      <th></th>
      <th>Predicted: Non-Car</th>
      <th>Predicted: Car</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Actual: Non-Car</strong></td>
      <td align="center">286</td>
      <td align="center">14</td>
    </tr>
    <tr>
      <td><strong>Actual: Car</strong></td>
      <td align="center">2</td>
      <td align="center">298</td>
    </tr>
  </tbody>
</table>

<table style="width: 48%;">
  <thead>
    <tr>
      <th colspan="3" align="center">Worst: KNN (n=7)</th>
    </tr>
    <tr>
      <th></th>
      <th>Predicted: Non-Car</th>
      <th>Predicted: Car</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Actual: Non-Car</strong></td>
      <td align="center">300</td>
      <td align="center">0</td>
    </tr>
    <tr>
      <td><strong>Actual: Car</strong></td>
      <td align="center">105</td>
      <td align="center">195</td>
    </tr>
  </tbody>
</table>

</div>

* **Insight & Conclusion:**
  * **Random Forest** achieves an exceptionally low False Negative rate (only 2 missed cars). This is critical for real-world parking management systems where failing to detect an occupied space leads to system failure.
  * **KNN ($n=7$)**, on the other hand, suffers heavily from False Negatives (105 missed cars). This indicates that the high-dimensional flattened image data introduces significant distance noise, rendering distance-based neighbor voting ineffective for this specific computer vision task.

## Visual Detection Results
The image below demonstrates the system's inference on the first frame of `video.gif`. The system successfully cropped 76 parking spaces based on coordinate data and applied the trained model to infer their status. Occupied spaces are dynamically annotated with **green bounding boxes**.

![Parking Detection Result](./ML_Models/first_frame_result.png)


## Project Structure
* `model.py`: The core AI engine containing data preprocessing and model encapsulation classes.
* `detection.py`: Image processing logic, implementing the `crop` function and video annotation.
* `main.py`: The main controller for executing experiments, evaluating models, and generating predictions.

# YOLOv7 Car Detection & Classification

## Project Overview
This project implements a binary image classification and detection system (Car vs. Non-car) using the **YOLOv7** framework. It covers the complete pipeline from environment setup and dataset processing to model inference and performance evaluation.

## Development Environment
- **Platform**: Google Colab
- **Language**: Python 3.12
- **Model**: YOLOv7
- **Image Size**: `--img-size 384`

## Dataset
The dataset features two main categories:
- `car`: Images containing vehicles.
- `non-car`: Background or environmental images without vehicles.

## Detection Results
Here is an example of the model's inference, showing accurate bounding boxes around detected vehicles:

![Inference Result](./YoloV7/vc_143.png)

## Performance Evaluation
The model demonstrates high sensitivity and stability. The detailed evaluation metrics on the test set are as follows:
- **Overall Accuracy**: **97.5%** (585 / 600)
- **False Positive Rate (FPR)**: 5.0% (15 / 300)
- **False Negative Rate (FNR)**: **0.0%** (0 / 300)

### Training Metrics
The training process stabilized efficiently. Below is the metric curves (e.g., Loss, mAP):

![Training Results](./YoloV7/results.png)

