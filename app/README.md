# Front end: HAR under Burst Packet Loss (Gradio web app)

An interactive web application for the trained **Loss-aware CNN + Augmentation** model.

**What it does**
1. Select a subject (1–10), an activity and a 2-second sensor window from the MHEALTH dataset.
2. Set the **packet loss rate** (0–50%) and the **burst length** (1–20 samples).
3. The app simulates burst packet loss, zero-fills the lost packets, adds the availability mask and runs the CNN.
4. It shows the predicted activity, the top-5 class probabilities and a plot of the original vs received signal with the lost packets highlighted.

Subject 10 is the unseen test subject, so its predictions show real generalization.

## Run in Google Colab (easiest)
Create a new Colab notebook and run one cell:
```python
!git clone https://github.com/Hemid001/mhealth-burst-packet-loss-har.git
%cd mhealth-burst-packet-loss-har
!pip install -q gradio
!python app/app.py --share
```
Open the public `https://….gradio.live` link printed in the output.

## Run locally
```bash
pip install -r app/requirements.txt
python app/app.py
```
Then open http://127.0.0.1:7860. The MHEALTH dataset is downloaded automatically on the first start.

## Files
| File | Description |
|---|---|
| `app.py` | Gradio application (data loading, burst loss simulation, prediction, plots) |
| `model/Loss-aware_CNN_plus_Aug.pt` | Trained model weights exported by the notebook |
| `requirements.txt` | Python packages for the app |

![Front end screenshot](../outputs/figures/frontend_screenshot.png)
