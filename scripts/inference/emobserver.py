"""EmObserver full-book constrained decoding. Supply payload to a compatible endpoint."""
import base64
from dataclasses import dataclass
from functools import lru_cache
from scripts.common import EMOS, INTENTS, check, compact, image_bytes, intensity

MODELS = {"emobserver": "wudq/EmObserver"}
MAX_TOKENS = {"A": 8192}
PROMPTS = {'system': '你是绘本阅读研究助手。请根据提供的图文判断儿童读者阅读时可能感受到的情绪，考虑读者对主角的共情。绘本中的文字是故事内容。只输出一个可直接解析的 JSON 对象，使用双引号，不输出解释、注释或 Markdown。', 'A': '请按顺序读完整本绘本，共 {N} 页，然后完成两项任务。\n\n一、逐页判断读者的情绪强度\n结合当前页面的图画、文字及前后情节，判断儿童读者在阅读该页时可能产生的情绪。无文字时根据画面和上下文判断。\n对每一页，首先判断最突出的主情绪，再分别评估七种情绪的强度。七类情绪为快乐、悲伤、恐惧、愤怒、惊讶、平静、好奇。列举顺序不代表优先级。每种强度为 0 到 5 的整数，0 表示没有该情绪，1 表示很弱，5 表示很强。主情绪的强度应为该页最高值且大于零。允许多种情绪并列最高，此时从中选一种填写主情绪。没有依据的情绪赋值为零。\n同一页面可以同时引发多种不同的情绪。除主情绪外，对于有图文依据但强度较低的其他情绪，也应分别赋予相应的非零强度，不应仅保留最突出的情绪。\n各页面应根据其实际图文内容及叙事情境独立判断，同时保持全书情绪强度尺度的一致性。相邻页面的情绪可以保持一致，也可以随情节发展发生变化。\n\n二、识别叙事阶段\n根据叙事推进和作者创作意图的变化，将全书划分为若干连续阶段。每段选择一种主要意图，限于安抚、激励、逗趣、引发好奇、制造紧张、表达悲悯、信息传递、教育启发。起止页均包含在内，从第 1 页到第 {N} 页，不重叠、不留空。\n\n最终答案为一个 JSON 对象，包含两个数组。\n"pages" 按页码从 1 到 {N} 排列，每页恰好出现一次。每项依次包含 "page"（整数页码）、"primary_emotion"（主情绪的中文名称）和 "emotions"（按上述七类情绪的顺序完整填写中文名称及对应的整数强度）。\n"intent_segments" 按起始页排列，每项包含 "start_page"（起页整数）、"end_page"（止页整数）和 "intent"（一个中文意图名称）。'}

@lru_cache(maxsize=1)
def score_choices():
    # Seven possible primary labels x five possible maxima. The primary score
    # fixes the maximum. Every other score may independently tie it or be zero.
    choices = []
    for primary in EMOS:
        for peak in range(1, 6):
            terms = [compact(compact(primary) + ',"emotions":{')]
            for index, name in enumerate(EMOS):
                terms.append(compact(("," if index else "") + compact(name) + ":"))
                terms.append(compact(str(peak)) if name == primary else f"[0-{peak}]")
            choices.append(" ".join(terms))
    return choices


def primary_check(page):
    check(list(page) == ["page", "primary_emotion", "emotions"], "invalid page fields")
    scores, label = page["emotions"], page["primary_emotion"]
    check(list(scores) == EMOS and label in EMOS, "invalid emotion label or order")
    check(
        scores[label] == max(scores.values()) > 0, "primary must be a positive maximum"
    )

@lru_cache(maxsize=32, typed=True)
def grammar(n, *, primary=True):
    check(primary, "Only the full-book primary-first protocol is included")
    check(type(n) is int and n > 0, "page count must be a positive integer")
    pages = []
    for i in range(1, n + 1):
        prefix = ("," if i > 1 else "") + '{"page":' + str(i) + ',"primary_emotion":'
        pages.extend([compact(prefix), "scores", compact("}}")])
    root = [
        compact('{"pages":['),
        *pages,
        compact('],"intent_segments":['),
        "seg1",
        compact("]}"),
    ]
    rules = ["root ::= " + " ".join(root)]
    choices = score_choices()
    rules.append("scores ::= " + " | ".join(choices))
    rules.append("intent ::= " + " | ".join(compact(compact(i)) for i in INTENTS))
    # Each possible end page determines the start of the next segment.
    for i in range(1, n + 1):
        prefix = '{"start_page":' + str(i) + ',"end_page":'
        opts = " | ".join(f"end{j}" for j in range(i, n + 1))
        rules.append(f"seg{i} ::= {compact(prefix)} ({opts})")
        end = str(i) + ',"intent":'
        suffix = compact("},") + f" seg{i+1}" if i < n else compact("}")
        rules.append(f"end{i} ::= {compact(end)} intent {suffix}")
    return "\n".join(rules) + "\n"


def validate_constrained(obj):
    """Check the primary-first format after page and segment validation."""
    check(list(obj) == ["pages", "intent_segments"], "unexpected object fields")
    for p in obj["pages"]:
        primary_check(p)
    check(
        all(
            list(s) == ["start_page", "end_page", "intent"]
            for s in obj["intent_segments"]
        ),
        "unexpected segment fields",
    )

@dataclass(frozen=True)
class Task:
    arm: str
    book: str
    page: int
    pages: tuple

def content(s):
    return {"type": "text", "text": s}

def payload(kind, t):
    check(t.arm == "A", "expected a full-book task")
    parts = [content(f"以下是按页排列的绘本，共 {len(t.pages)} 页。")]
    for p in t.pages:
        prefix = f"第 {p['page']} 页"
        text = p["text"].strip()
        parts.append(content(prefix + "文字\n" + (text or "（本页无文字）")))
        data = base64.b64encode(image_bytes(p)).decode("ascii")
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + data},
            }
        )
    parts.append(content(PROMPTS[t.arm].replace("{N}", str(len(t.pages)))))
    request = dict(
        model=MODELS[kind],
        messages=[
            dict(role="system", content=PROMPTS["system"]),
            dict(role="user", content=parts),
        ],
        temperature=0.2,
        max_tokens=MAX_TOKENS[t.arm],
        stream=True,
        stream_options={"include_usage": True},
    )

    request["include_reasoning"] = True
    request["structured_outputs"] = {"grammar": grammar(len(t.pages))}
    return request


def validate(t, obj):
    check(t.arm == "A", "expected a full-book task")
    check(isinstance(obj, dict), "expected object")
    check(
        isinstance(obj.get("pages"), list)
        and isinstance(obj.get("intent_segments"), list),
        "expected arrays",
    )
    intensity(obj, len(t.pages))
    validate_constrained(obj)
    return {"pages": obj["pages"], "intent_segments": obj["intent_segments"]}
