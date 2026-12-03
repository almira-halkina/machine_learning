"""Trial scrape for Plan B: photo posts and their captions from public Telegram previews.

Reads t.me/s/<handle> pages (the same public web preview as the Pipeline 1 crawler), keeps posts
that carry at least one photo, downloads the photos (resized to at most 512 px on the long side)
and writes one row per post to posts.csv.

Run on a laptop:
    pip install requests beautifulsoup4 pillow pandas
    python scrape_images.py                      # default: 11 channels, 120 photo posts each
    python scrape_images.py --per-channel 40     # quicker test run

It is resumable: rerunning skips photos already on disk and posts already in the channel's JSONL file.
About 2 minutes per channel at the default settings.
"""
import argparse
import io
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from PIL import Image

BASE_URL = "https://t.me/s/{handle}"
HEADERS = {"User-Agent": "Mozilla/5.0 (research crawler for a university ML course; low rate)"}
BG_URL_RE = re.compile(r"background-image:\s*url\(['\"]?([^'\")]+)['\"]?\)")

# My four channels plus seven reference channels, one or two of each outlet type
DEFAULT_CHANNELS = [
    "nexta_live", "Ateobreaking", "theinsider", "zerkalo_io",          # my feed
    "rian_ru", "tass_agency", "belta_telegramm",                        # state media
    "meduzalive", "bbcrussian", "uniannet", "rybar",                    # exile, international, Ukrainian, pro-war
]


def html_to_text(node):
    """Text of a message node with <br> kept as line breaks (same as Pipeline 1)."""
    if node is None:
        return ""
    for br in node.find_all("br"):
        br.replace_with("\n")
    return node.get_text().strip()


def photo_urls(msg):
    """Photo URLs of one message, in order; an album gives several. Reply and link-preview thumbnails are skipped."""
    urls = []
    for a in msg.select("a.tgme_widget_message_photo_wrap"):
        if a.find_parent(class_="tgme_widget_message_reply") is not None:
            continue
        m = BG_URL_RE.search(a.get("style", ""))
        if m:
            urls.append(m.group(1))
    return urls


def parse_page(html, handle):
    """Parse one t.me/s page into post dicts, with photo URLs."""
    soup = BeautifulSoup(html, "html.parser")
    posts = []
    for msg in soup.select("div.tgme_widget_message[data-post]"):
        if "service_message" in msg.get("class", []):
            continue
        try:
            post_id = int(msg["data-post"].split("/")[-1])
        except ValueError:
            continue
        time_tag = msg.select_one("a.tgme_widget_message_date time[datetime]")
        date_utc = (datetime.fromisoformat(time_tag["datetime"]).astimezone(timezone.utc).isoformat()
                    if time_tag else None)
        text_node = next((c for c in msg.select("div.tgme_widget_message_text")
                          if c.find_parent(class_="tgme_widget_message_reply") is None), None)
        fwd = msg.select_one(".tgme_widget_message_forwarded_from_name")
        posts.append({
            "channel": handle,
            "post_id": post_id,
            "date_utc": date_utc,
            "text": html_to_text(text_node),
            "forwarded_from": fwd.get_text(strip=True) if fwd else None,
            "has_video": int(msg.select_one(".tgme_widget_message_video_player") is not None),
            "photo_urls": photo_urls(msg),
        })
    return posts


def get(session, url, max_retries=4):
    """GET with retries on dropped connections and HTTP 429."""
    for attempt in range(max_retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 20 * (attempt + 1))))
            continue
        return r
    return None


def save_photo(session, url, path, max_side=512):
    """Download one photo and save it as JPEG with the long side at most max_side pixels."""
    if path.exists():
        return True
    r = get(session, url)
    if r is None or r.status_code != 200:
        return False
    try:
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return False
    img.thumbnail((max_side, max_side))
    img.save(path, "JPEG", quality=88)
    return True


def scrape_channel(session, handle, out_dir, per_channel, max_pages, max_photos_per_post):
    """Walk back through a channel until per_channel photo posts are stored."""
    img_dir = out_dir / "images" / handle
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "raw" / f"{handle}.jsonl"
    jsonl.parent.mkdir(exist_ok=True)
    done = {}
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["post_id"]] = row
    seen_all, before, n_pages = 0, None, 0
    t0 = time.time()
    with jsonl.open("a", encoding="utf-8") as f:
        while sum(1 for r in done.values() if r["n_photos"] > 0) < per_channel and n_pages < max_pages:
            url = BASE_URL.format(handle=handle) + (f"?before={before}" if before else "")
            r = get(session, url)
            n_pages += 1
            posts = parse_page(r.text, handle) if r is not None and r.status_code == 200 else []
            if not posts:
                print(f"  {handle}: empty page (HTTP {getattr(r, 'status_code', 'none')}); stopping")
                break
            seen_all += len(posts)
            for p in sorted(posts, key=lambda p: -p["post_id"]):
                if p["post_id"] in done or not p["photo_urls"]:
                    continue
                files = []
                for k, u in enumerate(p["photo_urls"][:max_photos_per_post]):
                    path = img_dir / f"{p['post_id']}_{k}.jpg"
                    if save_photo(session, u, path):
                        files.append(str(path.relative_to(out_dir)))
                    time.sleep(random.uniform(0.1, 0.3))
                row = {k: v for k, v in p.items() if k != "photo_urls"}
                row.update(n_photos=len(files), n_photos_in_post=len(p["photo_urls"]), image_files=";".join(files))
                done[p["post_id"]] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            new_before = min(p["post_id"] for p in posts)
            if new_before == before or new_before <= 1:
                break
            before = new_before
            time.sleep(random.uniform(1.5, 3.0))
    n_photo_posts = sum(1 for r in done.values() if r["n_photos"] > 0)
    print(f"  {handle}: {n_photo_posts} photo posts from {n_pages} pages "
          f"({seen_all} posts seen) in {time.time() - t0:.0f}s")
    return {"channel": handle, "pages": n_pages, "posts_seen": seen_all, "photo_posts": n_photo_posts,
            "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channels", nargs="*", default=DEFAULT_CHANNELS)
    ap.add_argument("--per-channel", type=int, default=120, help="photo posts to keep per channel")
    ap.add_argument("--max-pages", type=int, default=60, help="stop a channel after this many pages")
    ap.add_argument("--max-photos-per-post", type=int, default=4, help="cap on album photos saved per post")
    ap.add_argument("--out", default="trial_data")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    session = requests.Session()
    stats = []
    for h in args.channels:
        print(f"{h} ...")
        try:
            stats.append(scrape_channel(session, h, out_dir, args.per_channel, args.max_pages,
                                        args.max_photos_per_post))
        except Exception as e:                      # keep going; a rerun resumes this channel
            print(f"  {h}: stopped ({e!r}); rerun to resume")

    rows = []
    for p in sorted((out_dir / "raw").glob("*.jsonl")):
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    posts = pd.DataFrame(rows)
    posts = posts[posts.n_photos > 0].drop_duplicates(["channel", "post_id"])
    posts.to_csv(out_dir / "posts.csv", index=False)
    pd.DataFrame(stats).to_csv(out_dir / "scrape_stats.csv", index=False)
    print(f"\nwrote {len(posts)} photo posts, {posts.n_photos.sum()} photos -> {out_dir / 'posts.csv'}")
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
