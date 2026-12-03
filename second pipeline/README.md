# Pipeline 2: Mapping My News Space

Placing Telegram news channels by meaning (sentence embeddings) and by pictures (CLIP), and testing whether my
feed is as broad as Pipeline 1 concluded. The full write-up is `report.pdf`.

## Files

| File | What it does | Where it runs |
|---|---|---|
| `plan_a_embeddings.ipynb` | **Part A (text).** Embeds the Pipeline 1 corpus with rubert-tiny2 and multilingual-e5-large, compares four models on placing unseen channels (leave one channel out), few-shot curve, latent maps, Ward clustering, echo score on embedding clusters, channel-level bootstrap. Run with all outputs. | Google Colab, T4 GPU |
| `plan_b_images.ipynb` | **Part B (images).** CLIP embeddings of photo posts, template/repost merging, zero-shot tags with hand-checked precision, visual echo score, photo vs caption probes. Run with all outputs. | Laptop CPU |
| `scrape_images.py` | Scrapes recent photo posts and captions from the channels' public Telegram web previews. | Laptop |
| `trial_clip.py` | Go/no-go trial run before Part B: data, caption alignment, zero-shot tags, watermark control. | Laptop |
| `label_tags.py` | Hand check of the zero-shot tags: numbered photo sheets, answers typed in the terminal. | Laptop |
| `report.pdf` | The report. | |

## How to reproduce

1. **Part A** needs `processed_v1.pkl` from Pipeline 1 (folder `first pipeline`) in Google Drive at
   `MyDrive/cs156-news-diet/`. Open `plan_a_embeddings.ipynb` in Colab with a T4 GPU and run all cells.
   Embeddings and results are cached in `MyDrive/cs156-news-diet/a2/`, so a rerun takes a few minutes.
2. **Part B**: `pip install requests beautifulsoup4 pillow pandas sentence-transformers torch scikit-learn matplotlib tabulate`, then
   ```
   python scrape_images.py
   python label_tags.py          # after the notebook has written trial_data/partB/tag_validation_v2.csv
   python -m jupyter nbconvert --to notebook --execute --inplace plan_b_images.ipynb
   ```

## Data not included

The scraped photos (`trial_data/images/`) are not uploaded: they are other outlets' copyrighted images, and some show identifiable
people. Rerunning `scrape_images.py` collects the then-current posts, so results will differ slightly from the report.
The Pipeline 1 text corpus is likewise kept out of the repository; see `first pipeline` for how it was built.

