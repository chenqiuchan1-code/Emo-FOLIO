"""Shared contracts for inference and GPU training."""
import json, re, hashlib
from pathlib import Path

HOME = Path(__file__).resolve().parent
DATA = HOME.parent / "results" / "inputs"
EMOS = "快乐 悲伤 恐惧 愤怒 惊讶 平静 好奇".split()
INTENTS = "安抚 激励 逗趣 引发好奇 制造紧张 表达悲悯 信息传递 教育启发".split()

def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p, v):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(compact(v) + "\n", encoding="utf8")
    tmp.replace(p)


def rows(name):
    return [
        json.loads(x)
        for x in (DATA / (name + ".jsonl")).read_text(encoding="utf8").splitlines()
    ]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def image_bytes(page):
    b = (DATA / page["image"]).read_bytes()
    if digest(b) != page["sha256"]:
        raise ValueError("Image fingerprint mismatch: " + page["image"])
    return b


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse(text):
    if "<answer>" in text:
        text = text.rsplit("<answer>", 1)[1].split("</answer>")[0]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = re.sub(r"^\x60{3}(?:json|txt)?|\x60{3}$", "", text.strip(), flags=re.I)
    return json.loads(text.strip())


def stages(segs, n):
    start = 1
    for s in segs:
        a, b, t = s["start_page"], s["end_page"], s["intent"]
        check(
            type(a) == type(b) == int and a == start <= b <= n and t in INTENTS,
            "invalid segment",
        )
        start = b + 1
    check(start == n + 1, "incomplete segmentation")


def labels(obj, n):
    check(len(obj["pages"]) == n, "page count")
    for i, (p, e, sec, tr) in enumerate(obj["pages"], 1):
        check(
            type(p) == int
            and p == i
            and e in EMOS
            and isinstance(sec, list)
            and isinstance(tr, list),
            "bad direct page",
        )
        check(
            all(k in EMOS for k in sec) and len(set([e] + sec)) == len(sec) + 1,
            "bad secondary",
        )
        check(
            all(k[:-1] in EMOS and k[-1] in "+-=" for k in tr)
            and len({k[:-1] for k in tr}) == len(tr),
            "bad trend",
        )
        check(i > 1 or not tr, "first page trend")
    stages([dict(start_page=a, end_page=b, intent=t) for a, b, t in obj["segments"]], n)


def intensity(obj, n, emotion_only=False):
    check(len(obj["pages"]) == n, "missing or extra pages")
    for i, p in enumerate(obj["pages"], 1):
        e = p["emotions"]
        check(
            type(p["page"]) == int
            and p["page"] == i
            and set(e) == set(EMOS)
            and all(type(v) == int and 0 <= v <= 5 for v in e.values()),
            "invalid intensities on page " + str(i),
        )
    if not emotion_only:
        stages(obj["intent_segments"], n)


def eligible_emotions(previous, current):
    """Only used to prepare and validate supervised targets. Never supplied at inference."""
    if previous is None:
        return set()
    return (
        {previous[1], *previous[2]}
        & {current[1], *current[2]}
        & {previous[1], current[1]}
    )


from PIL import Image
ROOT = HOME.parent
DEV = ROOT / "data"

def txt(b):
    return tuple(x["text"] for x in b["pages"])


def target(g):
    x = {
        "pages": [
            [
                p["page"],
                p["labels"]["primary_emotion"],
                p["labels"]["secondary_emotions"],
                p["labels"]["prev_trend_marks"],
            ]
            for p in g["pages"]
        ],
        "segments": [
            [s["start_page"], s["end_page"], s["intent"]] for s in g["intent_segments"]
        ],
    }
    labels(x, len(g["pages"]))
    previous = None
    for row in x["pages"]:
        eligible = eligible_emotions(previous, row)
        row[3] = [mark for mark in row[3] if mark[:-1] in eligible]
        check({mark[:-1] for mark in row[3]} == eligible, "incomplete trend annotation")
        previous = row
    return x


def batch(folder, golds, dev):
    out = []
    for file in sorted(folder.glob("book_*.json"), key=lambda x: int(x.stem[5:])):
        key = file.stem
        b = read(file)
        g = read(golds / (key + "_annotated.json"))
        check(
            key == b["book_id"] == g["book_id"] and txt(b) == txt(g),
            key + " annotation mismatch",
        )
        try:
            t = target(g)
        except Exception:
            print("check", dev, key)
            raise
        pages = []
        for i, p in enumerate(b["pages"], 1):
            check(p["page"] == g["pages"][i - 1]["page"] == i, key + " page order")
            f = (file.parent if dev else ROOT) / b["picture_dir"] / p["image"]
            if not dev and not f.is_file():
                f = file.parent / b["picture_dir"] / p["image"]
            dest = DATA / ("dev_images" if dev else "local_images") / key / f"{i}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(f) as orig:
                im = orig.convert("RGB")
                s = min(1, 512 / max(im.size))
                if s < 1:
                    im = im.resize(tuple(int(n * s) for n in im.size))
                im.save(dest, format="JPEG", quality=85)
            pages.append(
                dict(
                    page=i,
                    text=p["text"],
                    image=str(dest.relative_to(DATA)),
                    sha256=digest(dest.read_bytes()),
                )
            )
        row = dict(book_id=key, pages=pages)
        if dev:
            row["target"] = t
        out.append(row)
    return out


def write(k, b):
    (DATA / (k + ".jsonl")).write_text(
        "".join(compact(x) + "\n" for x in b), encoding="utf8"
    )

