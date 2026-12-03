"""Trial analysis for Plan B: does multilingual CLIP see anything useful in my channels' photos?

Run after scrape_images.py, from the same folder:
    pip install sentence-transformers torch pillow pandas scikit-learn matplotlib tabulate
    python trial_clip.py                  # reads trial_data/, writes trial_data/report/

CPU is enough for the trial (about 1,300 photos x 2 views, a few minutes). The script answers five
questions and ends with a go / no-go line for each:

  1. Data:       did the scrape give enough photo posts per channel?
  2. Alignment:  does CLIP match a photo to its own Russian caption (retrieval recall@k vs chance)?
  3. Content:    what do the photos show (zero-shot tags), and does my feed's mix differ from the reference set?
  4. Signal:     can a linear probe tell channels apart from photos alone, and does it survive cropping
                 the borders, where watermarks and logos sit?
  5. Templates:  how many photos are near-identical branded cards or reposts?

Image encoder: clip-ViT-B-32. Caption encoder: clip-ViT-B-32-multilingual-v1, a multilingual student
model trained to map text into the same space as the CLIP image encoder.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 156
DIET = ["nexta_live", "Ateobreaking", "theinsider", "zerkalo_io"]

# Zero-shot content tags. English prompts work with the multilingual text encoder and keep the tags readable.
TAGS = {
    "destroyed building": "a photo of a building destroyed by a strike",
    "fire / explosion": "a photo of fire, smoke or an explosion",
    "soldiers / military": "a photo of soldiers or military equipment",
    "drone / missile": "a photo of a drone or a missile",
    "politicians meeting": "a photo of politicians at an official meeting",
    "speaker at podium": "a photo of a person speaking at a podium or press conference",
    "portrait": "a close-up portrait photo of one person",
    "protest / crowd": "a photo of a protest or a crowd in the street",
    "police / arrest": "a photo of police officers or an arrest",
    "courtroom": "a photo of a courtroom or a defendant",
    "map": "a map",
    "chart / infographic": "an infographic or a chart with numbers",
    "text card / document": "a screenshot of text or a document",
    "TV still": "a still frame from a TV news broadcast",
    "city / street": "a photo of a city street or buildings",
    "nature / weather": "a photo of nature, snow or weather",
}


# ---------------------------------------------------------------- encoders
def load_encoders():
    """Image and caption encoders that share one embedding space."""
    from sentence_transformers import SentenceTransformer
    img_model = SentenceTransformer("clip-ViT-B-32")
    txt_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")
    return img_model, txt_model


def center_crop(img, keep=0.6):
    """Central part of the image; drops the borders and corners where channels put watermarks."""
    w, h = img.size
    dw, dh = int(w * (1 - keep) / 2), int(h * (1 - keep) / 2)
    return img.crop((dw, dh, w - dw, h - dh))


def embed_images(model, paths, crop=False, batch=64):
    """L2-normalised CLIP embeddings of the images (optionally centre-cropped)."""
    out = []
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        if crop:
            imgs = [center_crop(im) for im in imgs]
        out.append(model.encode(imgs, batch_size=batch, normalize_embeddings=True, show_progress_bar=False))
    return np.vstack(out)


def embed_texts(model, texts, batch=64):
    return model.encode(list(texts), batch_size=batch, normalize_embeddings=True, show_progress_bar=False)


# ---------------------------------------------------------------- analyses
def retrieval(img_emb, txt_emb, ks=(1, 5, 10)):
    """Image -> caption retrieval over the whole pool: recall@k, median rank, and chance levels."""
    sims = img_emb @ txt_emb.T
    ranks = (sims > np.diag(sims)[:, None]).sum(axis=1) + 1      # rank of the true caption (1 = best)
    n = len(ranks)
    return {"pool": n, "median_rank": float(np.median(ranks)),
            **{f"R@{k}": float((ranks <= k).mean()) for k in ks},
            **{f"chance_R@{k}": k / n for k in ks}}


def jsd(q, p, eps=1e-12):
    """Jensen-Shannon divergence in base 2 (same definition as Pipeline 1)."""
    q, p = np.asarray(q) + eps, np.asarray(p) + eps
    q, p = q / q.sum(-1, keepdims=True), p / p.sum(-1, keepdims=True)
    m = 0.5 * (q + p)
    kl = lambda a, b: (a * np.log2(a / b)).sum(-1)
    return 0.5 * kl(q, m) + 0.5 * kl(p, m)


def probe(X, y, n_splits=5):
    """Macro-F1 of a logistic-regression probe with stratified 5-fold CV, and the chance level."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    pred = cross_val_predict(clf, X, y, cv=cv)
    rng = np.random.default_rng(SEED)
    chance = np.mean([f1_score(y, rng.permutation(y), average="macro") for _ in range(50)])
    return f1_score(y, pred, average="macro"), chance, pred


def near_duplicates(emb, channels, thr=0.95):
    """Share of photos with a near-identical photo in the same channel (templates) or in another (reposts)."""
    sims = emb @ emb.T
    np.fill_diagonal(sims, 0)
    same = channels[:, None] == channels[None, :]
    within = ((sims >= thr) & same).any(axis=1)
    cross = ((sims >= thr) & ~same).any(axis=1)
    return within, cross


def contact_sheet(paths, title, out, n_cols=6):
    """Grid of thumbnails, for checking the tags by eye."""
    n = len(paths)
    if n == 0:
        return
    rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(rows, n_cols, figsize=(2 * n_cols, 2 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, p in zip(np.atleast_1d(axes).ravel(), paths):
        ax.imshow(Image.open(p).convert("RGB"))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="trial_data")
    args = ap.parse_args()
    data = Path(args.data)
    rep = data / "report"
    rep.mkdir(exist_ok=True)
    lines = []                                         # the summary, written to summary.md at the end

    def say(s=""):
        print(s)
        lines.append(s)

    posts = pd.read_csv(data / "posts.csv")
    posts["text"] = posts["text"].fillna("")
    posts["main_image"] = [str(data / f.split(";")[0]) for f in posts.image_files]
    posts["group"] = np.where(posts.channel.isin(DIET), "my feed", "reference")

    # 1. Data ---------------------------------------------------------------
    say("# Plan B trial: multilingual CLIP on channel photos\n")
    counts = posts.groupby("channel").agg(photo_posts=("post_id", "size"), photos=("n_photos", "sum"),
                                          with_caption=("text", lambda s: (s.str.len() > 20).mean()),
                                          albums=("n_photos_in_post", lambda s: (s > 1).mean()))
    stats_file = data / "scrape_stats.csv"
    if stats_file.exists():
        st = pd.read_csv(stats_file).set_index("channel")
        counts = counts.join(st[["posts_seen", "seconds"]])
        counts["photo_share"] = counts.photo_posts / counts.posts_seen
    say("## 1. Data\n")
    say(counts.round(2).to_markdown())
    enough = (counts.photo_posts >= 80).sum()
    data_ok = enough >= 0.8 * len(counts)
    say(f"\n{enough}/{len(counts)} channels have at least 80 photo posts. "
        f"**Data: {'GO' if data_ok else 'NO-GO'}**\n")

    # Embeddings ----------------------------------------------------------------
    img_model, txt_model = load_encoders()
    t0 = time.time()
    E_full = embed_images(img_model, posts.main_image.tolist())
    sec_per_img = (time.time() - t0) / len(posts)
    E_crop = embed_images(img_model, posts.main_image.tolist(), crop=True)
    has_cap = (posts.text.str.len() > 20).to_numpy()
    T = embed_texts(txt_model, posts.text.str.slice(0, 400))
    np.savez_compressed(rep / "embeddings.npz", full=E_full, crop=E_crop, text=T)
    say(f"Embedding speed: {sec_per_img * 1000:.0f} ms per photo on this machine "
        f"(about {sec_per_img * 30000 / 60:.0f} min for 30,000 photos).\n")

    # 2. Alignment: photo -> own caption -----------------------------------------
    say("## 2. Does CLIP match a photo to its own caption?\n")
    r_all = retrieval(E_full[has_cap], T[has_cap])
    per_ch = {ch: retrieval(E_full[has_cap & (posts.channel == ch).to_numpy()],
                            T[has_cap & (posts.channel == ch).to_numpy()])
              for ch in posts.channel.unique() if (has_cap & (posts.channel == ch).to_numpy()).sum() >= 20}
    say(f"Pool of all {r_all['pool']} captioned photos: R@1 = {r_all['R@1']:.3f} (chance {r_all['chance_R@1']:.3f}), "
        f"R@10 = {r_all['R@10']:.3f} (chance {r_all['chance_R@10']:.3f}), median rank {r_all['median_rank']:.0f}.\n")
    say(pd.DataFrame(per_ch).T[["pool", "R@1", "R@10", "chance_R@10", "median_rank"]].round(3).to_markdown())
    lift = r_all["R@10"] / r_all["chance_R@10"]
    align_ok = lift >= 3
    say(f"\nR@10 is {lift:.1f}x chance. **Alignment: {'GO' if align_ok else 'WEAK'}** "
        f"(rule: at least 3x chance means captions and photos share content CLIP can see).\n")

    # 3. Content: zero-shot tags -----------------------------------------------------
    say("## 3. What do the photos show? (zero-shot tags)\n")
    tag_names = list(TAGS)
    P = embed_texts(txt_model, list(TAGS.values()))
    S = E_full @ P.T
    posts["tag"] = np.array(tag_names)[S.argmax(axis=1)]
    posts["tag_margin"] = np.sort(S, axis=1)[:, -1] - np.sort(S, axis=1)[:, -2]
    mix = pd.crosstab(posts.channel, posts.tag, normalize="index").reindex(columns=tag_names, fill_value=0)
    diet_mix = mix.loc[[c for c in DIET if c in mix.index]].mean()
    ref_mix = mix.loc[[c for c in mix.index if c not in DIET]].mean()
    say(pd.DataFrame({"my feed": diet_mix, "reference": ref_mix,
                      "log ratio": np.log((diet_mix + 1e-3) / (ref_mix + 1e-3))}).round(3)
        .sort_values("log ratio").to_markdown())
    say(f"\nJS divergence of the tag mix, my feed vs reference set: {jsd(diet_mix, ref_mix):.4f}\n")
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(mix) + 2))
    im = ax.imshow(mix.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(tag_names)), tag_names, rotation=60, ha="right")
    ax.set_yticks(range(len(mix)), [f"{c} *" if c in DIET else c for c in mix.index])
    fig.colorbar(im, label="share of channel's photos")
    ax.set_title("Zero-shot tag mix per channel (* = my feed)")
    fig.tight_layout()
    fig.savefig(rep / "fig_tag_mix.png", dpi=130)
    plt.close(fig)
    sheets = rep / "tag_check"
    sheets.mkdir(exist_ok=True)
    for t in tag_names:
        top = posts[posts.tag == t].sort_values("tag_margin", ascending=False).main_image.head(6).tolist()
        rnd = posts[posts.tag == t].sample(min(6, (posts.tag == t).sum()), random_state=SEED).main_image.tolist()
        contact_sheet(top + rnd, f"{t}: top row = most confident, bottom row = random",
                      sheets / f"{t.replace(' / ', '_').replace(' ', '_')}.png")
    say("Check the tags by eye: `report/tag_check/` has one sheet per tag (6 most confident + 6 random). "
        "**Content: GO if at least 4 of the 6 random photos fit the tag on most sheets.**\n")

    # 4. Signal: linear probes ---------------------------------------------------------
    say("## 4. Can photos tell channels apart?\n")
    y_ch = posts.channel.to_numpy()
    y_grp = posts.group.to_numpy()
    rows = []
    for name, X in [("photo (full)", E_full), ("photo (centre crop, no borders)", E_crop),
                    ("caption text", T), ("photo + caption", np.hstack([E_full, T]))]:
        f_ch, c_ch, pred = probe(X, y_ch)
        f_g, c_g, _ = probe(X, y_grp)
        rows.append({"features": name, "channel macro-F1": f_ch, "channel chance": c_ch,
                     "my feed vs reference macro-F1": f_g, "feed chance": c_g})
        if name.startswith("photo (centre"):
            pred_crop = pred
    res = pd.DataFrame(rows).set_index("features")
    say(res.round(3).to_markdown())
    full, crop = res.iloc[0, 0], res.iloc[1, 0]
    chance = res.iloc[0, 1]
    signal_ok = crop >= 2 * chance
    say(f"\nCropping the borders changes channel macro-F1 from {full:.3f} to {crop:.3f}. "
        f"A big drop means the probe was reading watermarks and logos, not content. "
        f"**Signal: {'GO' if signal_ok else 'NO-GO'}** (rule: centre-crop F1 at least 2x chance).\n")
    cm = pd.crosstab(pd.Series(y_ch, name="true"), pd.Series(pred_crop, name="predicted"), normalize="index")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    ax.set_title("Channel probe on centre-cropped photos (rows sum to 1)")
    fig.tight_layout()
    fig.savefig(rep / "fig_probe_confusion.png", dpi=130)
    plt.close(fig)

    # 5. Templates and reposts ---------------------------------------------------------
    say("## 5. Branded templates and reposts\n")
    within, cross = near_duplicates(E_full, y_ch)
    tmpl = pd.DataFrame({"channel": y_ch, "template_like": within, "cross_channel_repost": cross})
    say(tmpl.groupby("channel").mean().round(3).to_markdown())
    say("\nA channel where most photos are near-identical cards (same template, new text) has little visual "
        "content to analyse; those photos should be dropped or treated as text.\n")

    # PCA map of photo embeddings -----------------------------------------------------
    Z = PCA(n_components=2, random_state=SEED).fit_transform(E_crop)
    fig, ax = plt.subplots(figsize=(8, 7))
    for ch in sorted(set(y_ch)):
        m = y_ch == ch
        ax.scatter(Z[m, 0], Z[m, 1], s=10 if ch not in DIET else 18, alpha=0.6,
                   marker="o" if ch not in DIET else "^", label=ch)
    ax.legend(fontsize=7, markerscale=1.5, frameon=False)
    ax.set_title("Photo embeddings (centre crop), first two principal components")
    fig.tight_layout()
    fig.savefig(rep / "fig_pca_photos.png", dpi=130)
    plt.close(fig)

    posts.drop(columns=["image_files"]).to_csv(rep / "posts_tagged.csv", index=False)
    verdict = {"data": bool(data_ok), "alignment": bool(align_ok), "signal": bool(signal_ok)}
    say("## Verdict\n")
    say(json.dumps(verdict))
    say("Include images in A2 if data, alignment and signal are GO and the tag sheets look right. "
        "Otherwise keep Plan A and mention the trial in one paragraph as a tested-and-rejected extension.")
    (rep / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {rep / 'summary.md'} and figures")


if __name__ == "__main__":
    main()
