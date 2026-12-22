# Hand-Washing Stage Classification

Classifies the 8 stages of the WHO hand-washing technique from photos, using a convolutional neural network built from scratch and MobileNetV2 transfer learning (TensorFlow/Keras).

Built for the Data-driven Artificial Intelligence module (BSc Computer Science, University of Huddersfield, 2025/26).

## Results

| Model | Test accuracy (16 images) |
|---|---|
| Baseline CNN (from scratch) | 37.5% |
| MobileNetV2 (transfer learning + fine-tuning) | 68.8% |

Because the test set is small, the MobileNetV2 head was retrained on 5 different stratified splits: **61.3% ± 4.7%** mean test accuracy.

## What it does

1. **Data acquisition:** 80 photos (10 per stage) taken with a phone camera at one sink.
2. **Labelling errors:** every image inspected by hand; 29 of 80 (36%) flagged as possibly mislabelled or ambiguous, mostly because some stages look alike. The notebook checks whether flagged test images are harder to classify.
3. **Pre-processing:** EXIF orientation fixed, resized to 224 × 224, stratified 60/20/20 train/validation/test split done before any augmentation.
4. **Models:** a small 3-block CNN with data augmentation and dropout, compared with MobileNetV2 (ImageNet weights), trained head-first and then fine-tuned on its last 30 layers with a low learning rate.
5. **Evaluation:** learning curves (over- and underfitting), classification report, confusion matrix, misclassified images, and the 5-split robustness check.

## Limitations

One person, one sink and similar lighting, so the model may learn the background rather than the hand movement. With only 80 images, results vary noticeably between splits.

## How to run

The photos are not included in this repository. To reproduce, put your own images named `Stage_<N>_..._<k>_jpg.jpeg` in the working folder, open `handwash_classification.ipynb` (Jupyter or Google Colab) and run all cells.

Tech: Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib, Pillow
