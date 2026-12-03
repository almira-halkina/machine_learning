"""Hand check of zero-shot tags: one numbered photo sheet per tag, answers typed in the terminal.

Run from the folder that contains trial_data:
    python label_tags.py

For each tag it opens a sheet with that tag's photos numbered 1-8. Type one digit per photo, in order
(1 = the photo fits your definition of the tag, 0 = it does not), e.g. 10110111, and press Enter.
It writes the answers into trial_data/partB/tag_validation_v2.csv, keeping only the tags you labelled.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

TAGS_TO_CHECK = ["drone / missile", "soldiers / military", "map", "text card / screenshot"]
CSV = Path("trial_data/partB/tag_validation_v2.csv")
SHEETS = Path("trial_data/partB/label_sheets")
SHEETS.mkdir(parents=True, exist_ok=True)

val = pd.read_csv(CSV)
val["main_image"] = val["main_image"].str.replace("\\", "/", regex=False)
val = val[val.tag.isin(TAGS_TO_CHECK)].reset_index(drop=True)

answers = {}
for tag in TAGS_TO_CHECK:
    rows = val[val.tag == tag]
    n = len(rows)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax in axes.ravel():
        ax.axis("off")
    for k, (ax, path) in enumerate(zip(axes.ravel(), rows.main_image), start=1):
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title(f"#{k}", fontsize=16, fontweight="bold")
    fig.suptitle(f"Tag: {tag}  ({n} photos)", fontsize=16)
    fig.tight_layout()
    sheet = SHEETS / f"{tag.replace(' / ', '_').replace(' ', '_')}.png"
    fig.savefig(sheet, dpi=80)
    plt.show(block=False)
    plt.pause(0.5)
    while True:
        a = input(f"\n{tag}: type {n} digits (1 = fits, 0 = does not), in photo order #1..#{n}: ").strip().replace(" ", "")
        if len(a) == n and set(a) <= {"0", "1"}:
            break
        print(f"  need exactly {n} digits, each 0 or 1 - try again")
    plt.close(fig)
    answers[tag] = [int(c) for c in a]
    print(f"  {tag}: {sum(answers[tag])}/{n} correct")

val["correct"] = [answers[t][i] for t, i in zip(val.tag, val.groupby("tag").cumcount())]
val.to_csv(CSV, index=False)
print(f"\nsaved {CSV}\n")
summary = val.groupby("tag")["correct"].agg(correct="sum", checked="size")
summary["precision"] = (summary.correct / summary.checked).round(2)
print(summary.to_string())
