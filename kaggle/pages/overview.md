# Darkroom · Catch the edit

The fine lines on a feather have almost disappeared. Did someone blur the photo, shrink it, or save it at low JPEG quality? More than one answer can be true. Train a small CNN to spot the traces of each edit in a 64×64 crop.

## Your first run

Under Data, open `starter_kit/starter` and download `Darkroom.ipynb`. Import it into a Kaggle notebook, attach the competition data and run the cells. A CPU is enough.

Look at the mistakes the model was most sure about. Then try keeping the image at a higher resolution for one more layer. Does the model get better at spotting JPEG compression? What happens to its training speed?

## What counts

- **Practice** — Submit `submission.csv` to Kaggle for accuracy feedback.
- **Final** — Submit your source ZIP as described in Rules. We retrain each entry on CPU and score its probabilities on 6,000 new patches. This score decides the winners.

Enter solo. Submit your ZIP by **6 January 2027, 11:59 p.m. IST (18:29 UTC)**. A practice submission alone won't enter you in the final.
