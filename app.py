import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SEQ_LEN = 18          # same as training
SAMPLE_EVERY = 1 / 6  # Jester is 12 fps and every 2nd frame was taken
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"


class GestureLSTM(nn.Module):  # must match the training notebook
    def __init__(self, input_size, hidden_size, num_classes, num_layers=2, dropout=0.25):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.fc(self.dropout(hidden[-1]))


@st.cache_resource
def load_static_model():
    return joblib.load(MODELS_DIR / "static_model.joblib")


@st.cache_resource
def load_dynamic_model():
    ckpt = torch.load(MODELS_DIR / "dynamic_model.pt", map_location="cpu")
    dynamic = GestureLSTM(63, 64, len(ckpt["classes"]))
    dynamic.load_state_dict(ckpt["state"])
    dynamic.eval()
    return dynamic, ckpt["mean"].numpy(), ckpt["scale"].numpy(), ckpt["classes"]


@st.cache_resource
def load_detector():
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODELS_DIR / "hand_landmarker.task")
        ),
        num_hands=1, min_hand_detection_confidence=0.5))


def predict_static(model, pts):
    p = pts - pts[0]  # relative to wrist, as in training
    p = p / (np.max(np.abs(p)) or 1)
    probs = model.predict_proba(p.flatten()[None])[0]
    i = probs.argmax()
    return model.classes_[i], float(probs[i])


def motion(seq):
    """Return (frames with a hand, amount of movement)."""
    found = [s.reshape(21, 3) for s in seq if s.any()]
    if len(found) < 2:
        return len(found), 0.0
    wrist = np.array([p[0, :2] for p in found])
    spread = np.array([np.linalg.norm(p[4, :2] - p[8, :2]) for p in found])
    return len(found), float(max(np.ptp(wrist, axis=0).max(), np.ptp(spread)))


def predict_dynamic(model, mean, scale, classes, seq):
    x = (np.array(seq) - mean) / scale
    with torch.no_grad():
        probs = model(torch.tensor(x[None], dtype=torch.float32)).softmax(1)[0]
    i = int(probs.argmax())
    return classes[i], float(probs[i])


st.set_page_config(
    page_title="Hand Gestures Recognition",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("Hand Gestures Recognition")
st.caption("Real-time hand gesture recognition")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Confidence threshold", 0.3, 0.99, 0.7)
    flip = st.checkbox("Flip model input (if swipe direction is reversed)", False)

if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

_, control_col, _ = st.columns([1, 2, 1])
with control_col:
    mode = st.radio("Gesture type", ["Static", "Dynamic"], horizontal=True)
    button_label = "Stop camera" if st.session_state.camera_running else "Start camera"
    if st.button(button_label, type="primary", use_container_width=True):
        st.session_state.camera_running = not st.session_state.camera_running

run = st.session_state.camera_running
camera_col, details_col = st.columns([1.7, 1])
with camera_col.container(border=True):
    st.subheader("Live preview")
    frame_box = st.empty()
    camera_hint_box = st.empty()

with details_col.container(border=True):
    st.subheader("Recognition")
    result_box = st.empty()
    confidence_box = st.empty()

with details_col.container(border=True):
    st.subheader("Gesture guide")
    instruction_box = st.empty()
    gesture_list_box = st.empty()

result_box.metric("Detected gesture", "Waiting" if run else "Camera off")
confidence_box.metric("Confidence", "--")

if run:
    with st.spinner("Loading the model and camera..."):
        detector = load_detector()
        if mode == "Static":
            static = load_static_model()
            gesture_names = static.classes_
            instructions = "Hold one hand pose steady in front of the camera."
        else:
            dynamic, mean, scale, classes = load_dynamic_model()
            gesture_names = classes
            instructions = "Perform one clear hand movement at a time within the camera frame."

    instruction_box.info(instructions)
    gesture_list_box.markdown("**Gestures to try**")
    gesture_list_box.text("\n".join(map(str, gesture_names)))

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    votes = deque(maxlen=7)
    seq = deque(maxlen=SEQ_LEN)
    last_sample = 0.0
    shown, shown_conf, hold_until = "-", None, 0.0

    try:
        if not cap.isOpened():
            camera_hint_box.error(
                "Could not open the camera. Check that it is connected and camera access is allowed."
            )
        else:
            camera_hint_box.caption("Keep your hand clearly visible within the camera frame.")
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    camera_hint_box.error("Could not read a frame from the camera.")
                    break
                if flip:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                pts = None
                if res.hand_landmarks:
                    pts = np.array([[l.x, l.y, l.z] for l in res.hand_landmarks[0]])

                now = time.time()
                if mode == "Static":
                    if pts is None:
                        votes.clear()
                        shown, shown_conf = "-", None
                    else:
                        label, conf = predict_static(static, pts)
                        votes.append(label if conf >= threshold else "Unknown")
                        shown = Counter(votes).most_common(1)[0][0]
                        shown_conf = conf if shown == label and conf >= threshold else None
                elif now - last_sample >= SAMPLE_EVERY:
                    last_sample = now
                    seq.append(np.zeros(63) if pts is None else pts.flatten())
                    found, amount = motion(seq)
                    if len(seq) == SEQ_LEN:
                        label, conf = predict_dynamic(dynamic, mean, scale, classes, seq)
                        if now > hold_until and found >= 3 and amount > 0.12 and conf >= threshold:
                            shown, shown_conf, hold_until = label, conf, now + 2.0
                            seq.clear()
                    if now > hold_until:
                        shown, shown_conf = "-", None

                if pts is not None:
                    h, w = rgb.shape[:2]
                    for x, y, _ in pts:
                        cv2.circle(rgb, (int(x * w), int(y * h)), 4, (255, 0, 0), -1)

                # Mirror only the preview, so it feels natural to the user.
                frame_box.image(
                    rgb if flip else cv2.flip(rgb, 1),
                    channels="RGB",
                    output_format="JPEG",
                )
                result_box.metric("Detected gesture", shown if shown != "-" else "Waiting")
                confidence_box.metric(
                    "Confidence",
                    f"{shown_conf:.0%}" if shown_conf is not None else "--",
                )
    finally:
        cap.release()
else:
    if mode == "Static":
        instruction_box.info(
            "Hold one hand pose steady. Start the camera to see the supported poses."
        )
    else:
        instruction_box.info(
            "Perform one clear hand movement at a time. Start the camera to see supported movements."
        )
    gesture_list_box.caption("Supported gestures will appear here.")
    camera_hint_box.caption("Start the camera to begin.")
