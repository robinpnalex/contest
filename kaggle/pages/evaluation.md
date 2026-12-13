# How you win

Suppose a patch was sharpened. Two models both guess blur. One gave sharpening a 30% chance and the other gave it 1%. Kaggle marks both wrong. In the final, the second model pays a larger penalty for being so sure.

## Final ranking

We train your code from scratch on the full training set, then ask it for probabilities on photos held back from both earlier rounds. Each entry gets four CPU cores, 8 GiB of memory, 25 minutes to train and five minutes to predict, offline.

We score resize, filter and JPEG separately. For each question we take the probability assigned to the correct class, raise values below 0.001 to 0.001, then average the negative natural logs. That's your log loss.

**Confidence score = 1 − (your log loss / baseline log loss)**

The baseline predicts training class frequencies with one extra count per class. Matching it scores 0. Perfect predictions score 1. Overconfident mistakes can put you below zero.

The highest average of the three confidence scores wins. Final accuracy breaks a tie. If both scores match, entrants share a place.

## Kaggle practice

Submit 12,000 rows with columns `Id,Predicted`. Each patch has three rows. For example, `17_resize,2` predicts mild downscaling for patch 17. Use the class IDs in `classes.json`, starting at zero.

Kaggle reports the fraction of correct rows. The public board covers 30% of the practice patches. The private board covers the rest. Neither affects the final ranking.
