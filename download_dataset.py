"""Downloads a small, stratified music test set by random access into huge remote ZIP archives.

* AI: SONICS (Rahman et al., ICLR 2025) — end-to-end synthetic songs from Suno (chirp v2, v3,
  v3.5) and Udio (32, 130), distributed as MP3s inside ~3.5 GB ZIP parts on Hugging Face.
* Real: FMA "full" (Defferrard et al., ISMIR 2017) — untrimmed, Creative Commons-licensed tracks
  from the Free Music Archive, distributed as a single 943 GB ZIP.

Instead of downloading those archives, ``HTTPRangeFile`` exposes a remote file as a seekable
file object backed by HTTP Range requests (with a small block cache). Python's ``zipfile`` then
reads the central directory and only the sampled members: a few hundred MB in total.

Usage:  python download_dataset.py --per-generator 20 --real 100
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import time
import zipfile
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import requests

UA = "ai-music-detector/0.1 (research notebook; python-requests)"
SONICS = "https://huggingface.co/datasets/awsaf49/sonics/resolve/main/"
SONICS_PARTS = [f"fake_songs/part_{i:02d}.zip" for i in range(1, 11)]
FMA_FULL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
FMA_META = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"
# genres that overlap with what Suno/Udio produce (mostly songs with vocals)
FMA_GENRES = ("Pop", "Rock", "Hip-Hop", "Folk", "Electronic", "Soul-RnB", "Country", "Blues", "Jazz")


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file via HTTP Range requests + LRU block cache."""

    def __init__(self, url: str, session: requests.Session, block: int = 1 << 20, cache_blocks: int = 64):
        self.url, self.s, self.block = url, session, block
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.cache_blocks = cache_blocks
        self.pos = 0
        r = self._get(0, 0)
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def _get(self, start: int, end: int, retries: int = 5) -> requests.Response:
        for attempt in range(retries):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if r.status_code == 206:
                    return r
            except requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"range request failed: {self.url} [{start}-{end}]")

    def _block(self, i: int) -> bytes:
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        start = i * self.block
        data = self._get(start, min(start + self.block, self.size) - 1).content
        self.cache[i] = data
        if len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:                       # large member: one direct request, no caching
            data = self._get(self.pos, self.pos + n - 1).content
        else:
            out, p, end = [], self.pos, self.pos + n
            while p < end:
                i = p // self.block
                b = self._block(i)
                off = p - i * self.block
                take = min(len(b) - off, end - p)
                out.append(b[off:off + take])
                p += take
            data = b"".join(out)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def _extract(zf: zipfile.ZipFile, member: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(3):
        try:
            data = zf.read(member)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except Exception:
            time.sleep(3 * (attempt + 1))
    return False


def fetch_sonics(s: requests.Session, root: Path, per_gen: int, rng: random.Random) -> list[dict]:
    meta_path = root / "sonics_fake_songs.csv"
    if not meta_path.exists():
        meta_path.write_bytes(s.get(SONICS + "fake_songs.csv", timeout=600).content)
    meta = pd.read_csv(meta_path, usecols=["id", "algorithm", "filename", "duration", "genre", "no_vocal", "split"])
    zips = {p: zipfile.ZipFile(HTTPRangeFile(SONICS + p, s)) for p in SONICS_PARTS}
    where = {Path(n).stem: (p, n) for p, z in zips.items() for n in z.namelist() if n.endswith(".mp3")}
    meta = meta[meta.filename.isin(where) & (meta.split == "test")]
    dest = root / "sonics"
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for algo, g in sorted(meta.groupby("algorithm")):
        rows = g.sample(min(per_gen, len(g)), random_state=rng.randrange(1 << 30))
        for _, r in rows.iterrows():
            part, member = where[r.filename]
            name = f"{r.filename}.mp3"
            if _extract(zips[part], member, dest / name):
                out.append(dict(path=f"sonics/{name}", dataset="sonics", label="ai", system=algo,
                                genre=r.genre, vocals=not bool(r.no_vocal), license="CC BY-NC 4.0",
                                source=f"hf://awsaf49/sonics/{part}#{member}"))
        print(f"  [sonics] {algo}: {sum(o['system'] == algo for o in out)}", flush=True)
    return out


def fetch_fma(s: requests.Session, root: Path, n: int, rng: random.Random) -> list[dict]:
    meta_zip = zipfile.ZipFile(HTTPRangeFile(FMA_META, s))
    with meta_zip.open("fma_metadata/tracks.csv") as f:
        tracks = pd.read_csv(f, header=[0, 1], index_col=0, low_memory=False)
    t = pd.DataFrame({"genre": tracks[("track", "genre_top")], "license": tracks[("track", "license")],
                      "duration": tracks[("track", "duration")]})
    t = t[t.genre.isin(FMA_GENRES) & t.duration.between(90, 420)]
    full = zipfile.ZipFile(HTTPRangeFile(FMA_FULL, s))
    names = {int(Path(x).stem): x for x in full.namelist() if x.endswith(".mp3")}
    t = t[t.index.isin(names)]
    per_genre = max(1, n // len(FMA_GENRES))
    picks = pd.concat([g.sample(min(per_genre, len(g)), random_state=rng.randrange(1 << 30))
                       for _, g in t.groupby("genre")])
    dest = root / "fma"
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (tid, r) in enumerate(picks.iterrows()):
        name = f"{tid:06d}.mp3"
        if _extract(full, names[tid], dest / name):
            out.append(dict(path=f"fma/{name}", dataset="fma", label="real", system="human",
                            genre=r.genre, vocals=None, license=str(r.license),
                            source=f"{FMA_FULL}#{names[tid]}"))
        print(f"  [fma] {i + 1}/{len(picks)} {r.genre}", flush=True)
    return out


def build(root: Path, per_gen: int, n_real: int, seed: int = 0) -> Path:
    rng = random.Random(seed)
    s = _session()
    root.mkdir(parents=True, exist_ok=True)
    rows = fetch_sonics(s, root, per_gen, rng) + fetch_fma(s, root, n_real, rng)
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument("--per-generator", type=int, default=20)
    ap.add_argument("--real", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("manifest:", build(a.root, a.per_generator, a.real, a.seed))
