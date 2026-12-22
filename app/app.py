"""
Front end for the project
"Robust Human Activity Recognition under Burst Packet Loss with 1D CNNs (MHEALTH)".

A Gradio web application that:
  1. loads the MHEALTH dataset and the trained Loss-aware CNN + Augmentation model,
  2. lets the user pick a subject, an activity and a 2-second sensor window,
  3. simulates burst packet loss with a chosen loss rate and burst length,
  4. shows the original vs received signal (lost packets highlighted),
  5. predicts the activity and shows the class probabilities.

Run:
    pip install -r app/requirements.txt
    python app/app.py            # local:  http://127.0.0.1:7860
    python app/app.py --share    # Colab / public link (*.gradio.live)
"""

import argparse
import os
import urllib.request
import zipfile

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Configuration (identical to the notebook)
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("MHEALTH_DIR", os.path.join(HERE, "..", "MHEALTHDATASET"))
DATA_URL = "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip"
MODEL_PATH = os.path.join(HERE, "model", "Loss-aware_CNN_plus_Aug.pt")

WINDOW_SIZE = 100          # 2 s at 50 Hz
STEP_SIZE = 50             # 50 % overlap
TRAIN_SUBJECTS = range(1, 9)

SENSOR_COLUMNS = [
    "chest_acc_x", "chest_acc_y", "chest_acc_z",
    "ecg_1", "ecg_2",
    "ankle_acc_x", "ankle_acc_y", "ankle_acc_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
    "wrist_acc_x", "wrist_acc_y", "wrist_acc_z",
    "wrist_gyro_x", "wrist_gyro_y", "wrist_gyro_z",
    "wrist_mag_x", "wrist_mag_y", "wrist_mag_z",
]

ACTIVITY_NAMES = {
    1: "Standing", 2: "Sitting", 3: "Lying", 4: "Walking",
    5: "Climbing Stairs", 6: "Waist Bends", 7: "Arm Elevation",
    8: "Knee Bending", 9: "Cycling", 10: "Jogging", 11: "Running", 12: "Jumping",
}
CLASS_NAMES = [ACTIVITY_NAMES[i] for i in range(1, 13)]
NAME_TO_LABEL = {v: k for k, v in ACTIVITY_NAMES.items()}

PLOT_CHANNELS = {"Chest acc. X": 0, "Ankle acc. X": 5, "Wrist acc. X": 14}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model (same architecture as ActivityCNN in the notebook)
# ---------------------------------------------------------------------------
class ActivityCNN(nn.Module):
    def __init__(self, input_channels=24, n_classes=12):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, 64, 5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------------------------------
# Data loading and windowing
# ---------------------------------------------------------------------------
def ensure_dataset():
    """Download and extract MHEALTH if it is not available yet."""
    if os.path.isdir(DATA_DIR):
        return
    print("Downloading MHEALTH dataset ...")
    zip_path = os.path.join(HERE, "mhealth.zip")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(os.path.dirname(DATA_DIR))
    os.remove(zip_path)


def load_windows():
    """Cut every continuous activity segment into 100-sample windows (as in the notebook)."""
    windows, labels, subjects = [], [], []
    for sid in range(1, 11):
        df = pd.read_csv(os.path.join(DATA_DIR, f"mHealth_subject{sid}.log"),
                         sep=r"\s+", header=None)
        signals = df.iloc[:, :23].values
        lab = df.iloc[:, 23].values.astype(int)
        change = np.where(lab[1:] != lab[:-1])[0] + 1
        bounds = np.concatenate(([0], change, [len(lab)]))
        for start, end in zip(bounds[:-1], bounds[1:]):
            if lab[start] == 0:
                continue
            seg = signals[start:end]
            for j in range(0, len(seg) - WINDOW_SIZE + 1, STEP_SIZE):
                windows.append(seg[j:j + WINDOW_SIZE])
                labels.append(lab[start])
                subjects.append(sid)
    return (np.array(windows, dtype=np.float32), np.array(labels), np.array(subjects))


def simulate_burst_loss(n_steps, loss_rate, burst_length, seed):
    """Mask with 0 = lost packet, 1 = received (same logic as the notebook)."""
    rng = np.random.default_rng(seed)
    mask = np.ones(n_steps, dtype=np.float32)
    target = int(n_steps * loss_rate)
    lost, tries = 0, 0
    while lost < target and tries < 10000:
        tries += 1
        length = min(burst_length, target - lost)
        start = rng.integers(0, n_steps - length + 1)
        if np.all(mask[start:start + length] == 1):
            mask[start:start + length] = 0
            lost += length
    return mask


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------
ensure_dataset()
X_ALL, Y_ALL, S_ALL = load_windows()

train = X_ALL[np.isin(S_ALL, list(TRAIN_SUBJECTS))]
MEAN = train.mean(axis=(0, 1), keepdims=True)[0]
STD = train.std(axis=(0, 1), keepdims=True)[0]

MODEL = ActivityCNN(input_channels=24).to(device)
MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=device))
MODEL.eval()
print(f"Loaded {len(X_ALL)} windows and model from {MODEL_PATH} on {device}.")


def window_indices(subject, activity):
    return np.where((S_ALL == int(subject)) & (Y_ALL == NAME_TO_LABEL[activity]))[0]


# ---------------------------------------------------------------------------
# Prediction and plotting
# ---------------------------------------------------------------------------
def run(subject, activity, window_no, loss_pct, burst_length, seed):
    idx = window_indices(subject, activity)
    if len(idx) == 0:
        raise gr.Error("No windows for this subject/activity.")
    i = idx[min(int(window_no), len(idx) - 1)]

    x = (X_ALL[i] - MEAN) / (STD + 1e-8)                       # (100, 23) normalized
    mask = simulate_burst_loss(WINDOW_SIZE, loss_pct / 100, int(burst_length), int(seed))
    x_lost = x * mask[:, None]                                  # zero-fill lost packets
    x_in = np.concatenate([x_lost, mask[:, None]], axis=1)      # + availability mask

    with torch.no_grad():
        t = torch.tensor(x_in[None], dtype=torch.float32).permute(0, 2, 1).to(device)
        probs = torch.softmax(MODEL(t), dim=1)[0].cpu().numpy()

    pred = CLASS_NAMES[int(probs.argmax())]
    true = ACTIVITY_NAMES[int(Y_ALL[i])]
    correct = pred == true

    # --- figure: original vs received signal --------------------------------
    fig, axes = plt.subplots(len(PLOT_CHANNELS), 1, figsize=(11, 7), sharex=True)
    tt = np.arange(WINDOW_SIZE) / 50.0
    for ax, (name, ch) in zip(axes, PLOT_CHANNELS.items()):
        ax.plot(tt, x[:, ch], color="gray", ls="--", alpha=0.6, label="Original")
        received = np.where(mask == 1, x[:, ch], np.nan)
        ax.plot(tt, received, color="tab:blue", lw=1.6, label="Received")
        for k in np.where(mask == 0)[0]:
            ax.axvspan(tt[k] - 0.01, tt[k] + 0.01, color="red", alpha=0.18, lw=0)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Subject {subject} · {true} · loss {loss_pct:.0f}% · burst {int(burst_length)} "
                 f"(red = lost packets)")
    fig.tight_layout()

    lost_pct = 100 * (1 - mask.mean())
    verdict = "✅ Correct" if correct else "❌ Wrong"
    split = "train" if int(subject) <= 8 else ("validation" if int(subject) == 9 else "test (unseen)")
    summary = (f"### Prediction: **{pred}**  ({probs.max():.1%})\n"
               f"True activity: **{true}** → {verdict}\n\n"
               f"Packets lost in this window: **{lost_pct:.0f}%** · "
               f"Subject {subject} belongs to the **{split}** set.")

    return summary, {c: float(p) for c, p in zip(CLASS_NAMES, probs)}, fig


def update_slider(subject, activity):
    n = len(window_indices(subject, activity))
    return gr.update(maximum=max(n - 1, 0), value=0, label=f"Window number (0–{max(n - 1, 0)})")


# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="HAR under Burst Packet Loss") as demo:
    gr.Markdown(
        "# Human Activity Recognition under Burst Packet Loss\n"
        "Loss-aware 1D CNN (with data augmentation) trained on the **MHEALTH** dataset. "
        "Choose a sensor window, simulate wireless **burst packet loss**, and see how the "
        "model classifies the activity. Subject 10 is the unseen test subject."
    )
    with gr.Row():
        with gr.Column(scale=1):
            subject = gr.Dropdown([str(s) for s in range(1, 11)], value="10", label="Subject")
            activity = gr.Dropdown(CLASS_NAMES, value="Walking", label="Activity")
            window_no = gr.Slider(0, 59, value=0, step=1, label="Window number")
            loss = gr.Slider(0, 50, value=10, step=1, label="Packet loss rate (%)")
            burst = gr.Slider(1, 20, value=5, step=1, label="Burst length (samples, 1 = 20 ms)")
            seed = gr.Number(value=42, precision=0, label="Random seed for packet loss")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            probs = gr.Label(num_top_classes=5, label="Class probabilities")
    plot = gr.Plot(label="Original vs received sensor signal")

    inputs = [subject, activity, window_no, loss, burst, seed]
    outputs = [summary, probs, plot]
    subject.change(update_slider, [subject, activity], window_no)
    activity.change(update_slider, [subject, activity], window_no)
    btn.click(run, inputs, outputs)
    demo.load(run, inputs, outputs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="create a public *.gradio.live link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo.launch(share=args.share, server_port=args.port)
