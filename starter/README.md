# Darkroom · Catch the edit

A 64×64 patch might show a bird's feather or a patch of sky. Your CNN has to tell whether the image was resized, filtered or saved as JPEG. It gives one answer for each of the three questions.

## Start on Kaggle

1. Download `Darkroom.ipynb` from `starter_kit/starter` under Data. Import it into a Kaggle notebook and attach the Darkroom competition data under Input. A CPU works. A GPU is optional.
2. Run through section 1. Download `darkroom_output/submission.csv` from the notebook output and submit it on the competition page for practice.
3. Run sections 2 and 3. Record the confidence score for each question. Look at the mistakes before changing the model.
4. Edit the model cell and rerun from there. Keep the time budget fixed. Did the same change help with both blur and JPEG compression?

Save your notebook version. The model cell rewrites `model.py` when you run it. Make your edits in that cell so they survive a restart.

## Run locally

Put the extracted `starter/` folder beside the data. From the directory containing `train.npz`, run

```bash
python3 -m pip install -r starter/requirements.txt
python3 starter/run.py --data . --out darkroom_output --minutes 5
python3 starter/validate.py --data . --minutes 2
```

Validation retrains on four fifths of the training photos. It uses the final scoring formula on the rest. A random split by patch could put two crops from the same photo on opposite sides of the split.

## Enter the final

Use section 4 to make `<username>.zip`. Include every Python module your model imports and a short README about your method. Keep weights, images and predictions out. Check the Rules tab for the hand-in instructions. The CSV alone doesn't enter you in the final.

The organiser runs these commands separately, offline, on CPU. Put your chosen defaults in the source files.

```bash
python3 starter/train.py --data /inputs --out /output/model.pt --minutes 25
python3 starter/predict.py --model /inputs/model.pt --images /inputs/final.npz --out /output/final_probs.npz
```

Training sees `train.npz`, `train_params.csv` and `classes.json`. Prediction sees the new checkpoint, hidden images and `classes.json`. Write to the supplied paths. Return exactly three arrays in input order. Each row must contain finite, nonnegative probabilities summing to one.

| Array | Shape for N patches |
|---|---|
| `probs_resize` | N × 6 |
| `probs_filter` | N × 5 |
| `probs_jpeg` | N × 6 |
