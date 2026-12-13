# What's in a patch?

We made the patches from 600 CC0 photographs in [iNaturalist Open Data](https://github.com/inaturalist/inaturalist-open-data). Each photo belongs to just one round.

| Round | Photos | Patches | What you get |
|---|---:|---:|---|
| Training | 360 | 24,000 | Images, labels and edit settings |
| Practice | 90 | 4,000 | Images only |
| Final | 150 | 6,000 | Held back for judging |

## Read the labels

In `train.npz`, `X[i]` is a 64×64 RGB image with values from 0 to 255. The three numbers in `y[i]` describe the edits we applied. For example, `[2, 0, 5]` means a mild reduction in size, no filter and two JPEG saves.

- **Resize** covers no change, two levels each of shrinking and enlarging, and a neural 2× upscaler.
- **Filter** covers no filter, mild or strong blur, sharpening and a median filter.
- **JPEG** covers no added save, a single save in one of four quality ranges, or two saves. “Never” refers only to our editing process. The original photo may already have been a JPEG.

Use `classes.json` to decode the numbers. Some practice and final patches have an extra, undisclosed edit. You still answer the same three questions.

## Work with the files

`train_params.csv` follows training row order. Keep each `photo` group together when you split the data for validation. Otherwise, your model might recognise a photo it has already seen.

`dev.npz` contains the practice images in `X`. Keep them in order. The notebook in `starter_kit/starter` writes a CSV matching `sample_submission.csv`.
