# Deepfake Image Detection

Deep learning project for detecting AI-generated / manipulated ("deepfake") face images using CNNs, with Grad-CAM explainability.

## Notebooks

- `deepfake (1).ipynb` — early baseline notebook
- `deepfakefinal (2).ipynb` — final training pipeline
- `deepfakemodelv2.ipynb` — improved v2 architecture
- `notebook89e1ab8ded.ipynb` — Kaggle / scratch notebook

## Results

- `confusion.PNG` — confusion matrix of the final model
- `report.PNG` — classification report
- `Gradcam.PNG` — Grad-CAM heatmap example showing where the model attends
- `training_history_finetune.csv` — training/validation metrics per epoch (fine-tuning phase)

## Model weights — NOT in the repo

The trained Keras models (`deepfake_detector_model.h5`, `deepfake_final_model_v2.h5`) are excluded from this repository because they exceed GitHub's 100 MB file size limit. To reproduce, re-run the training notebook on the same dataset.

## How to run

```bash
pip install tensorflow numpy pandas matplotlib opencv-python scikit-learn jupyter
jupyter notebook "deepfakefinal (2).ipynb"
```

The dataset is not included in this repository.
