# Dataset information

**MHEALTH (Mobile HEALTH) Dataset**, UCI Machine Learning Repository
Link: https://archive.ics.uci.edu/dataset/319/mhealth+dataset
Direct download: https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip
Citation: Banos, O., Garcia, R., Saez, A. (2014). MHEALTH Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5TW22

The dataset is **not stored in this repository**. The notebook downloads and extracts it automatically (cell "DOWNLOAD MHEALTH DATASET").

| Property | Value |
|---|---|
| Subjects | 10 volunteers |
| Sensors | Shimmer2 units on chest, right wrist (lower arm) and left ankle |
| Signals | 23 channels: 3D accelerometers (chest, ankle, wrist), 2-lead ECG, 3D gyroscopes and magnetometers (ankle, wrist) |
| Sampling rate | 50 Hz |
| Raw samples | 1,215,745 (343,195 with an activity label) |
| Classes | 12 activities (label 0 = no activity, excluded) |
| Windows after preprocessing | 6,684 windows of 100 x 23 (2 s, 50% overlap) |

Activities: 1 Standing, 2 Sitting, 3 Lying, 4 Walking, 5 Climbing stairs, 6 Waist bends forward, 7 Frontal elevation of arms, 8 Knees bending (crouching), 9 Cycling, 10 Jogging, 11 Running, 12 Jump front & back.

Class distribution (windows): about 600 per class for classes 1–11 (553–600), and 192 for Jumping (minority class).
