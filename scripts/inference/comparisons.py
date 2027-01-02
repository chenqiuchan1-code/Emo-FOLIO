"""Comparison methods for full-book and windowed inference."""
from statistics import median
import base64
from scripts.inference import run_baselines as base
from scripts.common import EMOS, INTENTS, compact, check, parse, intensity, stages, image_bytes
from scripts.evaluation import evaluate as ev

def messages(b):
    parts = [dict(type="text", text=base.PROMPT_HEAD)]
    for p in b["pages"]:
        parts.append(
            dict(type="text", text=f"【第{p['page']}页 - 文字】\n{p['text'].strip()}\n")
        )
        parts.append(
            dict(
                type="image_url",
                image_url={
                    "url": "data:image/jpeg;base64,"
                    + base64.b64encode(image_bytes(p)).decode(),
                    "detail": "auto",
                },
            )
        )
    parts.append(dict(type="text", text=base.PROMPT_TAIL))
    return [dict(role="user", content=parts)]

# InternVL3.5-4B Full-book E2E constrained decoding.
def constrained_input(b):
    """Use exactly the same images, texts and stage task; change only output instructions."""
    from scripts.inference.emobserver import grammar

    n = len(b["pages"])
    prompt = base.PROMPT_TAIL
    prompt = prompt.replace('  "book_id": "<可留空或复用文件名>",\n', "")
    prompt = prompt.replace(
        '      "emotions": {', '      "primary_emotion": "<主情绪>",\n      "emotions": {'
    )
    prompt = prompt.replace(
        "页码必须连续覆盖整本书的页数（缺页请补 0 强度）。",
        f"共 {n} 页，按顺序逐页作答。无文字的页面也要依据图画和上下文判断。"
        "每页先独立选择最突出的主情绪，再为七类情绪分别评分。"
        "所选主情绪须为正的最高分（1 至 5）。允许多种情绪同时出现，允许并列最高。"
        "未出现的情绪记 0。类别顺序不代表优先级。",
    )
    check(
        "缺页" not in prompt
        and '"primary_emotion"' in prompt
        and '"book_id"' not in prompt,
        "baseline prompt changed",
    )
    msg = messages(b)
    msg[0]["content"][-1]["text"] = prompt
    return msg, {"structured_outputs": {"grammar": grammar(n, primary=True)}}


SUMMARY = """请完整阅读这本绘本的全部图文，生成简洁、连贯的故事摘要。
涵盖主要人物及其关系、故事背景、主要事件、情节转折和结局，保留关键因果关系。
综合图文信息，不引入书中没有的内容。仅输出一段不超过300字的中文摘要，不输出其他解释。"""

LOCAL = """结合全书摘要与窗口中相邻页面的图文，为当前窗口每页完成两项任务。
1. 预测读者在该页的七类情绪强度（快乐、悲伤、恐惧、愤怒、惊讶、平静、好奇），均为0至5的整数。
2. 用一句简短中文概述该页的主要事件及人物状态。
按原始页码逐页输出，连续覆盖第%d至第%d页，绝不重新编号。仅返回如下结构的JSON，不要解释：
{"pages":[{"page":页码,"emotions":{"快乐":整数,"悲伤":整数,"恐惧":整数,"愤怒":整数,"惊讶":整数,"平静":整数,"好奇":整数},"summary":"该页情节概述"}]}"""

INTEGRATE = """根据全书摘要和按原始页码排列的逐页情节概述、情绪判断，综合故事发展、人物经历和叙事功能的变化，
将整本绘本划分为若干连续的叙事阶段，并为每段选择一个主要创作意图。意图只能选：%s。
根据叙事功能决定边界，可以在任意相邻页之间切分。各段依次排列、互不重叠，从第1页完整覆盖到第%d页。
只输出以下结构的JSON，不要附加其他文字：
{"intent_segments":[{"start_page":起始页码,"end_page":结束页码,"intent":"意图标签"}]}"""


def spans(n, w):
    """Same nearest-page cuts as A5. No second round of short-window merging."""
    check(type(w) is int and 1 <= w <= n, "invalid W")
    cuts = [(2 * i * n + w) // (2 * w) for i in range(w + 1)]
    return [(a + 1, b) for a, b in zip(cuts, cuts[1:])]


def with_pages(pages, head, tail):
    msg = messages({"pages": pages})
    parts = msg[0]["content"]
    parts[0]["text"] = head
    parts[-1]["text"] = tail
    return msg


def full(text, n):
    obj = parse(text)
    intensity(obj, n)
    return obj


def summarize(book, ask):
    msg = with_pages(book["pages"], "请按原始页面顺序阅读以下绘本。", SUMMARY)
    text = ask("summary", msg).split("</think>")[-1].strip()
    check(bool(text), "empty summary")
    return text


def answer(book, summary, ask):
    header = (
        "以下全书摘要可用于理解故事发展和事件联系。请结合摘要与完整绘本完成任务，具体页面以原始图文为准。\n【全书摘要】\n"
        + summary
        + "\n【全书图文】\n"
        + base.PROMPT_HEAD
    )
    return full(
        ask("answer", with_pages(book["pages"], header, base.PROMPT_TAIL)),
        len(book["pages"]),
    )


def window(book, summary, w, ask):
    n = len(book["pages"])
    header = "【全书摘要】\n" + summary + "\n【当前窗口图文】"
    pages = []
    for left, right in spans(n, w):
        msg = with_pages(book["pages"][left - 1 : right], header, LOCAL % (left, right))
        chunk = parse(ask(f"win_{left}_{right}", msg))["pages"]
        check(len(chunk) == right - left + 1, "wrong window length")
        for i, p in enumerate(chunk, left):
            check(type(p["page"]) is int and p["page"] == i, "wrong global page")
            check(
                isinstance(p["summary"], str) and p["summary"].strip(),
                "missing local summary",
            )
            pages.append(dict(page=i, emotions=p["emotions"], summary=p["summary"]))
        intensity(
            {
                "pages": [
                    dict(page=j, emotions=q["emotions"]) for j, q in enumerate(chunk, 1)
                ]
            },
            len(chunk),
            True,
        )
    # Do not pass cut marks, stage count, reference model cues, or raw annotations.
    text = (
        INTEGRATE % ("、".join(INTENTS), n)
        + "\n【全书摘要】\n"
        + summary
        + "\n【逐页信息】\n"
        + compact(pages)
    )
    segs = parse(ask("integrate", [dict(role="user", content=text)]))["intent_segments"]
    stages(segs, n)
    return dict(
        pages=[dict(page=p["page"], emotions=p["emotions"]) for p in pages],
        intent_segments=segs,
    )


def consensus(predictions, n):
    check(len(predictions) >= 2, "need multiple independent samples")
    for pred in predictions:
        intensity(pred, n)
    pages = [
        dict(
            page=i + 1,
            emotions={
                e: round(median(p["pages"][i]["emotions"][e] for p in predictions))
                for e in EMOS
            },
        )
        for i in range(n)
    ]

    # Both arguments are predictions. Do not use gold even to break a tie.
    def similarity(i, j):
        return ev.segments_iou_f1_hungarian(
            predictions[i], predictions[j], iou_thresh=0.3
        )["segments_micro_f1"]

    from math import fsum

    scores = [
        fsum(similarity(i, j) for j in range(len(predictions)) if i != j)
        / (len(predictions) - 1)
        for i in range(len(predictions))
    ]
    winner = max(range(len(scores)), key=scores.__getitem__)
    return dict(
        pages=pages, intent_segments=predictions[winner]["intent_segments"]
    ), dict(
        agreement=scores,
        selected=winner + 1,
        distinct=len(
            {compact([x["pages"], x["intent_segments"]]) for x in predictions}
        ),
    )


def predict(method, book, ask, *, k=None, w=None):
    n = len(book["pages"])
    if method in ("e2e", "cot"):
        msg = messages(book)
        if method == "cot":
            msg[0]["content"][0]["text"] = base._apply_cot_prompt(
                base.PROMPT_HEAD, True, base.COT_HINT
            )
        return full(ask(method, msg), n), {}
    if method == "sc":
        check(type(k) is int and k >= 2, "K not calibrated")
        msg = messages(book)
        samples = [full(ask(f"sample_{i+1}", msg), n) for i in range(k)]
        return consensus(samples, n)
    check(method in ("sta", "hw"), "unknown method")
    if method == "hw":
        spans(n, w)
    summary = summarize(book, ask)
    if method == "sta":
        return answer(book, summary, ask), dict(summary_chars=len(summary))
    return window(book, summary, w, ask), dict(
        summary_chars=len(summary), windows=[list(s) for s in spans(n, w)]
    )
