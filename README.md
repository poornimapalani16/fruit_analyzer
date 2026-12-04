# Fruit Freshness Analyzer — Deep Learning Image Classification

A deep learning-based image classification project that analyzes fruit images and predicts their freshness-related class. The model was trained and evaluated in Google Colab, and the repository includes the trained Keras model and the application code for running predictions.

## Project Highlights

- Image classification across **six classes**
- Deep learning and transfer-learning concepts
- Approximately **93.29% test accuracy** reported during evaluation
- Trained model saved in Keras format
- Python application for using the trained model
- Class-label mapping stored separately for inference

## Repository Contents

| File | Purpose |
|---|---|
| `app.py` | Application code for loading the model and running predictions |
| `fruit_freshness_model.keras` | Saved trained Keras model |
| `class_names.json` | Class labels used by the model |
| `requirements.txt` | Python dependencies |
| `render.yaml` | Render deployment configuration |

## Workflow

```mermaid
flowchart TD
    A[Fruit Image] --> B[Image Preprocessing]
    B --> C[Trained Deep Learning Model]
    C --> D[Class Prediction]
    D --> E[Display Predicted Class]
```

## Model Evaluation

The project achieved approximately **93.29% test accuracy** during its reported evaluation.

Accuracy is a dataset-level metric and does not guarantee that every individual prediction will be correct. Performance may vary with image quality, lighting, background, camera angle, and fruit appearance.

## Technology Stack

- Python
- Deep Learning
- Keras
- TensorFlow
- Google Colab
- Image Classification
- Render deployment configuration

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/poornimapalani16/fruit_analyzer.git
cd fruit_analyzer
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```
Use the application interface to provide a fruit image and view the predicted class.

> The exact launch command and dependency versions should be checked against the current `app.py` and `requirements.txt` before publishing this README.

## Limitations

- The model predicts only among the classes represented in its training data.
- Accuracy can be affected by real-world image conditions that differ from the training dataset.
- Predictions should be treated as model estimates, not definitive food-safety judgments.

## Future Improvements

- Add a larger and more diverse dataset
- Evaluate per-class precision, recall, and confusion matrix
- Test robustness under different lighting and backgrounds
- Improve image preprocessing and inference feedback
- Add confidence display and clearer handling of uncertain predictions

## Author

**Poornima P**  
Computer Science and Engineering Student

- GitHub: [poornimapalani16](https://github.com/poornimapalani16)
- Repository: [fruit_analyzer](https://github.com/poornimapalani16/fruit_analyzer)

Built as a learning project focused on deep learning, image classification, and practical model deployment.
