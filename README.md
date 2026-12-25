# Hand Gestures Recognition

A Streamlit application for recognizing static and dynamic hand gestures from a live camera using MediaPipe hand landmarks.

## Gesture classes

| Mode | Supported gestures |
| --- | --- |
| Static | Fist, Like, Palm, Peace |
| Dynamic | Swiping Left, Zooming Out With Two Fingers |

## Project structure

```text
.
|-- app.py
|-- models/
|   |-- dynamic_model.pt
|   |-- hand_landmarker.task
|   `-- static_model.joblib
|-- notebooks/
|   |-- 01_landmark_extraction.ipynb
|   `-- 02_model_training.ipynb
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Setup

Create a virtual environment, install the pinned dependencies, and launch the app:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Datasets and notebooks

- **HaGRID** is used for static gesture data.
- **20BN-Jester** is used for dynamic gesture data.

The notebooks were written to run on Kaggle and expect the datasets to be available in that environment.

## Evaluation results

The following results are taken from the model-training notebook outputs:

| Model | Accuracy | Evaluation samples |
| --- | ---: | ---: |
| Static Random Forest | 95.53% | 358 |
| Dynamic LSTM | 95.00% | 60 |

## Limitation

Many Jester swipe frames have no detected hand, so dynamic accuracy may be lower when using a live camera.
