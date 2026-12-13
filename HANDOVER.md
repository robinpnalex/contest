# Darkroom in brief

[Darkroom](https://www.kaggle.com/competitions/darkroom-catch-the-edit-2027) is a solo competition for about 40 students. Given a 64×64 crop, can a model tell how the photo was resized, filtered and JPEG-compressed? Students learn to test an idea on unfamiliar photos and spot mistakes their model makes with high confidence.

## How we built it

We split 600 CC0 photos from [iNaturalist Open Data](https://github.com/inaturalist/inaturalist-open-data) before cropping them. That keeps two patches from the same photo from landing in different rounds.

| Round | Photos | Patches |
|---|---:|---:|
| Training | 360 | 24,000 |
| Kaggle practice | 90 | 4,000 |
| Final, generated after the deadline | 150 | 6,000 |

A Python script randomly applied edits and recorded the settings as labels. The [Kaggle notebook](starter/Darkroom.ipynb) trains a PyTorch CNN from scratch, shows its mistakes and exports both submissions. Students can run it without a local GPU.

## How we judge entries

Kaggle scores the practice CSV by accuracy. For the final, entrants submit a source ZIP. We retrain each entry offline on CPU for up to 25 minutes and allow five minutes for prediction. The [confidence score](kaggle/pages/evaluation.md) rewards models that give the correct answer a high probability. A confident mistake costs more than an uncertain one.

## What we tested

On the 4,000 practice patches, the starter reached **62.63% accuracy** and the Forensic CNN reached **71.05%**. Each had 25 minutes on a Kaggle T4 GPU. We tested the CPU judging workflow with shorter runs. Full-budget CPU accuracy is still unknown.

## Organiser handoff

Before inviting students, verify solo teams, notebook access, published rules and Team File Drop with a participant account. Check that both deadlines match **6 January 2027, 11:59 p.m. IST**.

For final judging, get the private organiser guide, scripts and held-back data directly from the host. Keep them out of this public repository.
