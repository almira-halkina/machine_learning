# Pipeline 3: Three Pipelines, One News Feed

CS156 Machine Learning, Final Pipeline. Almira Halkina.

Pipeline 1 said that my Telegram news feed is broader than 98% of comparable feeds, and Pipeline 2 said 51-61%. This project finds out why they
disagree and which measurement to trust. The full write-up is `report.pdf`.

**Answer:** Pipeline 2 used a text encoder that was too small. The ruler that does best in my tests says that my feed is broader than 97% of feeds
(95% interval 93-99%).

## Files

| File | What it does | Where it runs |
|---|---|---|
| `1_main_analysis.ipynb` | **The question.** UMAP derived and written from scratch in NumPy, BERTopic, six rulers that differ by one step at a time, tests of the rulers against labelled posts, and the channel that would widen my feed the most. | Google Colab, T4 GPU |
| `2_one_post.ipynb` | Follows one real post through BERTopic, with every number on the way. | Google Colab, CPU |
| `3_decoder.ipynb` | A decoder trained from scratch that turns CLIP embeddings back into 64x64 pictures, compared with PCA + ridge regression. | Google Colab, GPU or CPU |
| `4_extension.ipynb` | Other readers, other panels and other weeks; the same method on photos; topic pictures drawn by SD-Turbo. | Google Colab, T4 GPU |
| `requirements.txt` | Python packages | |
| `report.pdf` | The report | |

All notebooks are saved with their outputs.

## How to reproduce

The notebooks read and write `MyDrive/cs156-news-diet/` in Google Drive. Run them in order, because notebook 1 saves files that the others use.

1. **From Pipeline 1:** `processed_v1.pkl`. The 400 labelled posts are loaded from `first pipeline/data/`.
2. **From Pipeline 2:** the cached embeddings in `a2/`, and the scraped photos as `trial_data.zip` (only for notebooks 3 and 4).
3. Open a notebook in Colab and choose *Run all*. Slow results are cached in `a3/`.

All seeds are fixed (156), but UMAP can still give slightly different topics with other library versions.

## Data not included

The post texts and the scraped photos are not in this repository. The photos are the work of other outlets, and some show identifiable people. For the
same reason, I removed the outputs of two cells that show real photos (in notebooks 3 and 4). `first pipeline` and `second pipeline` contain the
code that collected the data.
