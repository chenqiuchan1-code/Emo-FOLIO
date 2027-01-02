"""Text-only and image-only MOSAIC inputs."""
from base64 import b64encode
import re
from mosaic import step_a as A, step_b as B, step_c as C
from scripts.common import EMOS, check, stages, intensity, image_bytes

MODES = ("text", "image")

def project(book, mode):
    check(mode in MODES, "unknown modality")
    keys = ("page", "text") if mode == "text" else ("page", "image", "sha256")
    return [{k: p[k] for k in keys} for p in book["pages"]]


def text(s):
    return {"type": "text", "text": s}


def image(p):
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + b64encode(image_bytes(p)).decode()
        },
    }


def messages(system, parts):
    return [{"role": "system", "content": system}, {"role": "user", "content": parts}]


def request_a(pages, mode):
    visual = mode == "image"
    sys = A.INSTRUCTIONS.replace(
        "文本线索仅来自文字内容；图像线索必须来自图像本体要素，禁止复述文本或主观评价。",
        "图像线索必须来自图像本体要素，禁止主观评价。" if visual else "文本线索仅来自文字内容。",
    )
    drop = "文本线索：" if visual else "图像线索："

    def omit(s):
        return "\n".join(line for line in s.splitlines() if drop not in line)

    head = (
        omit(A.PROMPT_HEAD)
        .replace("原始图文数据", "逐页插图" if visual else "逐页文字")
        .replace("以下四项", "以下三项")
    )
    parts = [text(head)]
    if visual:
        parts.append(text(A.VISUAL_CUES_STYLE_GUIDE.replace("文字未直说、但图中", "图中")))
    for p in pages:
        if visual:
            parts.extend([text(f"【第{p['page']}页 - 图片】"), image(p)])
        else:
            parts.append(text(f"【第{p['page']}页 - 文字】\n{p['text'].strip()}\n"))
    parts.append(text(omit(A.PROMPT_TAIL)))
    return messages(sys, parts)


def parse_a(raw, key, pages, mode):
    n = len(pages)
    # Accept an omitted section separator only when the summary and the first
    # numbered page are unambiguous. Keep every raw field and validate all pages.
    if "==PAGE_SUMMARIES==" not in raw and raw.strip().startswith("==BOOK_SUMMARY=="):
        raw = re.sub(r"(?m)^(?=[ \t]*#[ \t]*第1页[ \t]*$)", "==PAGE_SUMMARIES==\n", raw, count=1)
    raw = re.sub(r"(?m)^(语义摘要|候选情感|文本线索|图像线索):", r"\1：", raw)
    check(
        list(map(int, re.findall(r"(?m)^\s*#\s*第(\d+)页\s*$", raw)))
        == list(range(1, n + 1)),
        "A page coverage",
    )
    a = A.parse_stepA_txt(raw, key, n)
    check(bool(a["book_summary"]), "missing summary")
    for row, p in zip(a["page_summaries"], pages, strict=True):
        check(
            row["page"] == p["page"]
            and row["semantic"]
            and (
                1 <= len(row["emotion_candidates"]) <= 3
                or (
                    mode == "text"
                    and not p["text"].strip()
                    and not row["emotion_candidates"]
                )
            ),
            "A incomplete fields",
        )
        row["text_cues" if mode == "image" else "visual_cues"] = []
        if mode == "image":
            check(row["visual_cues"], "A missing visual evidence")
        elif p["text"].strip():
            check(row["text_cues"], "A missing text evidence")
        else:
            row["text_cues"] = []
    return a


def request_b(pages, mode, a):
    visual = mode == "image"
    sys = B._make_stepB_instructions(True).replace(
        "；可能还包含可选的原始图文页", "" if visual else "、逐页原始文字"
    )
    parts = [text(B._format_stepA(a, include_page_summaries=False))]
    for p in pages:
        i = p["page"]
        cues = B._format_stepA_page(
            a, i, include_text_cues=not visual, include_visual_cues=visual
        )
        parts.append(text(f"【StepA-第{i}页摘要线索】\n{cues}\n"))
        if not visual:
            parts.append(text(f"【第{i}页原始文字】\n{p['text'].strip()}\n"))
    return messages(sys, parts)


def parse_b(raw, n):
    # A standalone page number in the span field is an inclusive one-page range.
    # Do not infer missing pages or clip endpoints outside the book.
    raw = re.sub(r"(?m)^([ \t]*起止页[:：][ \t]*)(\d+)[ \t]*\r?$", r"\g<1>\2-\2", raw)
    ranges = re.findall(r"起止页[:：]\s*(\d+)\s*[-~—]\s*(\d+)", raw)
    check(len(ranges) == len(re.findall(r"起止页[:：]", raw)), "B malformed span field")
    check(all(int(i) <= int(j) for i, j in ranges), "B reversed span")
    seg = [
        dict(start_page=r["start"], end_page=r["end"], intent=r["intent"])
        for r in B.parse_segments(raw)
    ]
    check(len(ranges) == len(seg), "B malformed spans")
    stages(seg, n)
    return seg


def request_c(pages, mode, a, start, end, prev):
    visual = mode == "image"
    sys = C._build_instructions_for_step2(start > 1, visual, False)
    sys = sys.replace("上一窗口锚点提供的文字/线索", "上一窗口锚点提供的强度" if visual else "上一窗口锚点提供的文字和强度")
    sys = sys.replace("文字、StepA线索和原始图片", "StepA视觉线索和原始图片").replace(
        "；若未提供原始图片，不要臆测图片细节", ""
    )
    parts = [
        text(
            f"==WINDOW_META==\nstart_page={start}, end_page={end}, n_pages={end-start+1}\n"
        ),
        text("==WINDOW_CONTENT=="),
    ]
    for i in range(start, end + 1):
        p = pages[i - 1]
        cues = a["page_summaries"][i - 1]
        lines = [f"【第{i}页】"]
        if not visual:
            lines.extend(["页面文本：", p["text"].strip() or "(空)"])
        label, field = ("图像线索", "visual_cues") if visual else ("文本线索", "text_cues")
        if cues[field]:
            lines.extend(["", "页面线索：", f"- {label}：" + "、".join(cues[field])])
        if visual:
            lines.extend(["", "页面图片："])
        parts.append(text("\n".join(lines)))
        if visual:
            parts.append(image(p))
    if prev:
        parts.append(
            text(
                "==ANCHOR_HINT==\n（以下为上一块末尾两页的"
                + ("" if visual else "文字和")
                + "已确定强度，用于连续性比对）"
            )
        )
        for r in prev[-2:]:
            i = r["page"]
            lines = [f"# 锚点-第{i}页"]
            if not visual:
                lines.append("文字：" + (pages[i - 1]["text"].strip() or "(无文字)"))
            lines.append("已确定强度：" + "，".join(f"{e}={r['emotions'][e]}" for e in EMOS))
            parts.append(text("\n".join(lines)))
        parts.append(text("==END_ANCHOR=="))
    parts.append(text(C.PROMPT_TAIL.format(start=start)))
    return messages(sys, parts)


def parse_c(raw, start, end):
    check(
        not re.search(
            "(?:" + "|".join(EMOS) + r")\s*[=：:]\s*(?:[-+]|[0-9]{2}|[0-9]\.)", raw
        ),
        "C invalid integer",
    )
    scores = C.parse_window_txt(raw)["scores"]
    check([s["page"] for s in scores] == list(range(start, end + 1)), "C page order")
    for r in scores:
        check(set(r["emotions"]) == set(EMOS), "C missing emotion")
    return scores


def infer(book, mode, ask):
    pages = project(book, mode)
    n = len(pages)
    key = book["book_id"]
    a = ask("A", request_a(pages, mode), lambda raw: parse_a(raw, key, pages, mode))
    seg = ask("B", request_b(pages, mode, a), lambda raw: parse_b(raw, n))
    chunks = C._merge_short_stepb_chunks(
        [(s["start_page"], s["end_page"], s["intent"]) for s in seg]
    )
    pred = []
    for start, end, _ in chunks:
        msg = request_c(pages, mode, a, start, end, pred)
        pred.extend(ask(f"C_{start}_{end}", msg, lambda raw: parse_c(raw, start, end)))
    out = {"pages": pred, "intent_segments": seg}
    intensity(out, n)
    return out

def replace_demo(msg):
    tail = msg[-1]["content"][-1]
    before = tail["text"]
    template = "，".join(e + "=0" for e in EMOS)
    check(before.count(template) == 1 and before.count("=0") == 7, "unexpected format")
    tail["text"] = before.replace("=0", "=<整数>")
    check(tail["text"].replace("=<整数>", "=0") == before, "unexpected difference")

INTRO = '请依据各页的具体内容逐页判断情绪强度。\n以下仅为输出格式，各项数值均需根据对应页面独立填写。\n\n'

def change(msg):
    replace_demo(msg)
    tail=msg[-1]['content'][-1]
    check(tail['text'].count('=<整数>')==7, 'unexpected placeholder')
    tail['text']=INTRO+tail['text']

def complete_segments(raw,n):
    """Discard only trailing segments starting beyond a fully covered book."""
    import re
    try:
        return parse_b(raw,n)
    except ValueError:
        pass
    headers=list(re.finditer(r'(?m)^#\s*段\d+\s*$',raw))
    spans=[(int(i),int(j)) for i,j in re.findall(r'起止页[:：]\s*(\d+)\s*[-~—]\s*(\d+)',raw)]
    check(len(headers)==len(spans)==len(re.findall(r'起止页[:：]',raw)), 'malformed segmentation')
    ix=next((i for i,(left,right) in enumerate(spans) if left>n),len(spans))
    check(ix and all(left>n and (right>=left or right==n) for left,right in spans[ix:]),'ambiguous extra spans')
    prefix=raw if ix==len(spans) else raw[:headers[ix].start()]+'==END=='
    seg=parse_b(prefix,n)
    check([(r['start_page'],r['end_page']) for r in seg]==spans[:ix],'changed segmentation')
    return seg
