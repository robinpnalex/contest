# Darkroom · Catch the edit

The fine lines on a feather have almost disappeared. Did someone blur the photo, shrink it, or save it at low JPEG quality? More than one answer can be true.

Train a CNN from scratch to identify the edits in a 64×64 crop. Each patch gets three predictions, one each for resizing, filtering and JPEG compression.

**[Open the competition on Kaggle](https://www.kaggle.com/competitions/darkroom-catch-the-edit-2027)** · [Project handover](HANDOVER.md) · [Data](kaggle/pages/data.md) · [Scoring](kaggle/pages/evaluation.md) · [Rules](kaggle/pages/rules.md)

## Start on Kaggle

1. Download [Darkroom.ipynb](starter/Darkroom.ipynb) and import it into a Kaggle notebook.
2. Attach the Darkroom competition data. Run section 1 and submit the resulting CSV for practice.
3. Run sections 2 and 3. Look at the mistakes the model made with the most confidence. Try removing the first pooling layer. Does preserving detail help enough to justify the extra training time?

The [starter guide](starter/README.md) covers local setup, the model interface and final ZIP export. The [GPU benchmark](kaggle/gpu_benchmark/benchmark.ipynb) compares the starter with a CNN that downsamples later. It requires a GPU and trains each model for 25 minutes.

## How to enter

Enter solo by **6 January 2027, 11:59 p.m. IST (18:29 UTC)**. Kaggle ranks practice submissions by accuracy. For the final, submit your source ZIP following the competition rules. The organiser retrains your code on CPU and scores its probabilities on 6,000 fresh patches. Keep your entry private.

The images are available through Kaggle. This repository contains the participant code and [scoring formula](organiser/score.py).
