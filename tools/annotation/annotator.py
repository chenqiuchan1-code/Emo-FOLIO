# -*- coding: utf-8 -*-
"""Streamlit interface for page-, transition-, and stage-level annotation."""

import json
import os
from copy import deepcopy
from tempfile import NamedTemporaryFile
import base64
import io
import re
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from PIL import Image

# ===== 常量 =====
EMOTIONS = ["快乐", "悲伤", "恐惧", "愤怒", "惊讶", "平静", "好奇"]
TREND_CHOICES = {"递增(+)": "+", "递减(-)": "-", "不变(=)": "="}
INTENTS  = ["安抚", "激励", "逗趣", "引发好奇", "制造紧张", "表达悲悯", "信息传递", "教育启发"]

st.set_page_config(page_title="绘本情感标注器", layout="wide")

# ===== 样式 =====
st.markdown("""
<style>
/* 意图标签一行显示（必要时横向滚动） */
div.intent-row .stRadio > div { flex-wrap: nowrap; overflow-x: auto; }
div.intent-row .stMarkdown { margin-bottom: 0 !important; }

/* 顶部行中按钮更紧凑 */
div.intent-actions .stButton>button { padding: 0.35rem 0.6rem; border-radius: 8px; }

/* 列数按钮统一尺寸 */
div.gallery-controls .stButton>button {
  padding: 0.25rem 0.5rem;
  border-radius: 6px;
  line-height: 1;
  min-width: 2.2rem;
}

/* 画廊卡片文本可滚动（固定高度，内部滚动） */
.card-text {
  font-size: 0.85rem; color: #666;
  height: 100px;
  overflow-y: auto;
  overflow-x: hidden;
  padding-right: 2px;
}

/* 画廊阶段标注区域整体更紧凑 */
div[data-testid="stSlider"] {
  margin-bottom: 0.15rem;
}
div.intent-actions .stButton > button {
  padding: 0.28rem 0.55rem;
  border-radius: 8px;
}
div.gallery-controls .stButton > button {
  padding: 0.18rem 0.45rem;
  border-radius: 6px;
  line-height: 1;
  min-width: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ===== I/O =====
def read_book(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not obj.get("pages") or obj.get("book_id") != path.stem:
        raise ValueError("正文编号或页面异常")
    for i, page in enumerate(obj["pages"], 1):
        if page.get("page") != i:
            raise ValueError("正文页码不连续")
        ensure_labels_fields(page)
    obj.setdefault("intent_segments", [])
    return obj


def output_version(path: Path):
    if not path.exists():
        return None
    info = path.stat()
    return info.st_ino, info.st_mtime_ns, info.st_size


def load_progress(source, path):
    restored = deepcopy(source)
    if not path.exists():
        return restored
    saved = json.loads(path.read_text(encoding="utf-8"))
    pages = saved.get("pages", [])
    if saved.get("book_id") != source["book_id"] or len(pages) != len(source["pages"]):
        raise ValueError("已保存的书号或页数不一致")
    for p, old in zip(restored["pages"], pages):
        if any(p.get(k) != old.get(k) for k in ("page", "text", "image")):
            raise ValueError(f"已保存的第 {p['page']} 页与当前正文不一致")
        p["labels"] = old["labels"]
        ensure_labels_fields(p)
    segments = saved.get("intent_segments", [])
    if normalize_segments(segments, len(pages)) != segments:
        raise ValueError("已保存的阶段范围或意图无效")
    restored["intent_segments"] = segments
    apply_intent_segments_to_pages(restored)
    return restored


def save_progress(data, *, stages):
    # Keep the other annotation task exactly as last saved.
    ss = st.session_state
    path = ss.progress_path
    if output_version(path) != ss.progress_version:
        raise ValueError("文件已在其他窗口更改，请先重载")
    result = deepcopy(ss.saved_data)
    if stages:
        result["intent_segments"] = deepcopy(data["intent_segments"])
    else:
        result["pages"] = deepcopy(data["pages"])
    apply_intent_segments_to_pages(result)
    result["picture_dir"] = Path(os.path.relpath(ss.picture_dir, path.parent)).as_posix()
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(result, tmp, ensure_ascii=False, indent=2)
            tmp.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)
    ss.progress_version = output_version(path)
    ss.saved_data = result


def natural_sort_key(s: str):
    """
    Sort filenames by their numeric book IDs.
    """
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", s)]

# Initialize missing label fields.
def ensure_labels_fields(page: Dict[str, Any]) -> None:
    page.setdefault("labels", {})
    page["labels"].setdefault("primary_emotion", None)
    page["labels"].setdefault("secondary_emotions", [])
    page["labels"].setdefault("prev_trend_marks", [])
    page["labels"].setdefault("intent_tag", None)

# ===== 图片解析 =====
IMG_KEYS = ["image_resolved", "image", "image_path", "img", "pic"]

def resolve_image_path(page: Dict[str, Any], base_dir: Path, picture_dir: Path) -> Path:
    ir = page.get("image_resolved")
    if ir:
        p = Path(ir)
        if p.is_absolute() and p.exists():
            return p
        for c in [picture_dir / p, base_dir / "data" / "images" / p, base_dir / p]:
            if c.exists(): return c
    raw = None
    for k in IMG_KEYS[1:]:
        v = page.get(k)
        if v: raw = v; break
    if not raw:
        return Path()
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    for c in [picture_dir / p, base_dir / "data" / "images" / p, base_dir / p]:
        if c.exists(): return c
    return Path()

def show_image_fixed_height(img_path: Path, height: int = 420) -> None:
    try:
        img = Image.open(img_path)
        w, h = img.size
        scale = height / max(1, h)
        st.image(img, width=int(w * scale))
    except Exception:
        st.caption(f"（图片无法加载：{img_path}）")

def thumb_base64(ipath: Path, target_h: int = 170) -> str:
    try:
        img = Image.open(ipath)
        w, h = img.size
        scale = target_h / max(1, h)
        img = img.resize((int(w * scale), int(h * scale)))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""

# ===== 段落/阶段工具 =====
def segs_overlap(a1: int, a2: int, b1: int, b2: int) -> bool:
    return not (a2 < b1 or b2 < a1)

def check_no_overlap(segments: List[Dict[str, Any]], start: int, end: int) -> bool:
    for s in segments:
        if segs_overlap(start, end, int(s["start_page"]), int(s["end_page"])): return False
    return True

def normalize_segments(segments: List[Dict[str, Any]], total_pages: int) -> List[Dict[str, Any]]:
    clean = []
    for s in segments:
        try:
            a, b = int(s.get("start_page", 0)), int(s.get("end_page", 0))
            if b < a: a, b = b, a
            a, b = max(1, min(total_pages, a)), max(1, min(total_pages, b))
            intent = s.get("intent", None)
            if intent in INTENTS and a <= b:
                clean.append({"start_page": a, "end_page": b, "intent": intent})
        except Exception:
            continue
    clean.sort(key=lambda x: (x["start_page"], x["end_page"]))
    return clean

def apply_intent_segments_to_pages(data: Dict[str, Any]) -> None:
    """仅在内存里同步 intent_tag，便于 UI 呈现；此函数不写盘。"""
    segs = data.get("intent_segments") or []
    by_page = {}
    for s in segs:
        for pno in range(int(s["start_page"]), int(s["end_page"]) + 1):
            by_page[pno] = s["intent"]
    for pg in data.get("pages", []):
        ensure_labels_fields(pg)
        pg["labels"]["intent_tag"] = by_page.get(int(pg.get("page", 0)))

# Shared emotions and annotation state
def compute_overlap_emotions(prev_page: Dict[str, Any], curr_main: str, curr_subs: List[str]) -> List[str]:
    """
    趋势标注规则（primary_involved）：
    相邻页有同一情感，且该情感在两页中至少有一页是主情感，才要求标注趋势。
    也即：保留 主-主 / 主-副 / 副-主；排除纯 副-副 重合。
    """
    ensure_labels_fields(prev_page)

    prev_main = prev_page["labels"].get("primary_emotion")
    prev_subs = [e for e in (prev_page["labels"].get("secondary_emotions") or []) if e in EMOTIONS and e != prev_main]
    curr_subs = [e for e in (curr_subs or []) if e in EMOTIONS and e != curr_main]

    prev_all = set(prev_subs)
    curr_all = set(curr_subs)
    if prev_main in EMOTIONS:
        prev_all.add(prev_main)
    if curr_main in EMOTIONS:
        curr_all.add(curr_main)

    overlap = prev_all & curr_all
    primary_involved = {
        emo for emo in overlap
        if emo == prev_main or emo == curr_main
    }
    return sorted(primary_involved, key=lambda x: EMOTIONS.index(x) if x in EMOTIONS else 999)

def check_current_page(idx, data):
    page = data["pages"][idx]
    labels = page["labels"]
    main = labels["primary_emotion"]
    if main not in EMOTIONS:
        st.warning("请先为本页选择主情感。")
        return False
    if idx:
        required = compute_overlap_emotions(data["pages"][idx-1], main, labels["secondary_emotions"])
        for emo in required:
            if not any(mark[:-1] == emo for mark in labels["prev_trend_marks"]):
                st.warning(f"请先为情感「{emo}」选择趋势（+ / − / =）")
                return False
    return True


# ===== 全量校验（最后一页保存时使用） =====
def validate_all_pages_before_save(data: Dict[str, Any]) -> Dict[str, List[int]]:
    pages = data.get("pages") or []
    missing_main, missing_trend = [], []

    for i, pg in enumerate(pages):
        ensure_labels_fields(pg)
        main = pg["labels"].get("primary_emotion")
        subs = pg["labels"].get("secondary_emotions") or []
        page_no = int(pg.get("page") or i+1)

        if main not in EMOTIONS:
            missing_main.append(page_no)
            continue

        required = set(compute_overlap_emotions(pages[i-1], main, subs)) if i else set()
        marks = pg["labels"].get("prev_trend_marks") or []
        if (len(marks) != len(required) or
                any(not mark or mark[-1] not in "+-=" for mark in marks) or
                {mark[:-1] for mark in marks} != required):
            missing_trend.append(page_no)

    return {"missing_main": sorted(missing_main), "missing_trend": sorted(missing_trend)}

# ===== 侧边栏 =====
with st.sidebar:
    st.header("项目目录")
    default_base = st.session_state.get("base_dir", str(Path(__file__).resolve().parents[2]))
    base_dir_str = st.text_input("仓库根目录（读取 data/books 和 data/images；写入 outputs/annotations）", value=default_base, key="base_dir")
    base = Path(base_dir_str).expanduser()
    books_dir = base / "data" / "books"
    out_dir   = base / "outputs" / "annotations"
    out_dir.mkdir(parents=True, exist_ok=True)

    st.caption(f"📁 书库：{books_dir}")
    st.caption(f"💾 输出：{out_dir}")
    st.caption("载入前请先保存修改。页级与阶段标注各自保存。")

    options = sorted((p.name for p in books_dir.glob("*.json")), key=natural_sort_key)
    selected_json = st.selectbox("选择一本书", options=options, key="book_sel")
    if selected_json and (out_dir / f"{Path(selected_json).stem}_annotated.json").exists():
        st.caption("此书已有保存记录，载入时将恢复。")

    col_a, col_b = st.columns(2)
    with col_a:
        btn_load = st.button("载入/重载", type="primary", key="btn_load")
    with col_b:
        btn_fill = st.button("初始化缺失的标注字段", key="btn_fill")

    st.markdown("---")
    st.caption("显示参数")
    st.number_input("图片高度(px)", min_value=160, max_value=800, value=420, step=20, key="img_h")
    st.number_input("文本高度(px)", min_value=120, max_value=800, value=180, step=20, key="txt_h")

# ===== 加载数据 =====
if not selected_json:
    st.info("未找到绘本正文，请检查仓库目录。")
    st.stop()
data_path = (books_dir / selected_json).resolve()
if btn_load or "data" not in st.session_state:
    out_path = (out_dir / f"{data_path.stem}_annotated.json").absolute()
    try:
        source = read_book(data_path)
        version = output_version(out_path)
        data = load_progress(source, out_path)
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        st.error(f"无法恢复标注，原文件已保留。{exc}")
        st.stop()
    for key in list(st.session_state):
        if key.startswith(("main_", "sub_", "subchk_", "trend_", "txt_display_", "jump_")) or key in (
            "gallery_range", "gallery_intent_radio"
        ):
            del st.session_state[key]
    pd = source.get("picture_dir") or f"../images/{data_path.stem}"
    st.session_state.picture_dir = (data_path.parent / pd).resolve()
    st.session_state.loaded_source = str(data_path)
    st.session_state.progress_path = out_path
    st.session_state.progress_version = version
    st.session_state.saved_data = deepcopy(data)
    st.session_state.data = data
    st.session_state.idx = 0

if st.session_state.loaded_source != str(data_path):
    st.info("请点击「载入/重载」打开所选绘本。未保存的修改会丢失。")
    st.stop()

if btn_fill and "data" in st.session_state:
    for p in st.session_state.data.get("pages", []):
        ensure_labels_fields(p)
    st.success("已初始化各页缺失的标注字段。")

# ===== 主体区域 =====
if "data" not in st.session_state:
    st.stop()

data: Dict[str, Any] = st.session_state["data"]
picture_dir: Path = Path(st.session_state.get("picture_dir"))
pages: List[Dict[str, Any]] = data.get("pages", [])
if not pages:
    st.stop()

N = len(pages)
idx = int(st.session_state.get("idx", 0))
idx = max(0, min(N-1, idx))
page = pages[idx]
ensure_labels_fields(page)

st.title(f"绘本情感标注器 · {data.get('book_id', '未命名')}")

colL, colR = st.columns([1, 1])

with colL:
    st.subheader(f"第 {idx+1}/{N} 页")
    ipath = resolve_image_path(page, base, picture_dir)
    if ipath.is_file():
        show_image_fixed_height(ipath, st.session_state.get("img_h", 420))
    else:
        hint = None
        for k in IMG_KEYS:
            if page.get(k): hint = page.get(k); break
        if hint:
            st.warning(f"未找到图片：{hint}（已尝试 {picture_dir}、{base/'data'/'images'}、{base}）")
        else:
            st.info("本页 JSON 未提供 image 路径。")

    st.write("**文本：**")
    st.text_area(
        "文本", value=page.get("text", ""),
        height=st.session_state.get("txt_h", 180),
        disabled=True, key=f"txt_display_{page.get('page')}"
    )

with colR:
    st.subheader("当前页情感标注")

    main_key = f"main_{page.get('page')}"
    if (page["labels"].get("primary_emotion") in EMOTIONS) and (main_key not in st.session_state):
        st.session_state[main_key] = page["labels"]["primary_emotion"]
    if main_key in st.session_state and st.session_state[main_key] in EMOTIONS:
        _main_index = EMOTIONS.index(st.session_state[main_key])
    else:
        _main_index = None
    main_label = st.radio("主情感（单选）", EMOTIONS, index=_main_index, key=main_key)

    st.caption("副情感（可多选）")
    if main_label in EMOTIONS:
        sub_candidates = [e for e in EMOTIONS if e != main_label]
        agg_key = f"sub_{page.get('page')}_{main_label}"
        if agg_key not in st.session_state:
            st.session_state[agg_key] = [e for e in (page["labels"].get("secondary_emotions") or []) if
                                         e in sub_candidates]
        sub_cols = st.columns(4)
        for i, emo in enumerate(sub_candidates):
            chk = f"subchk_{page.get('page')}_{main_label}_{emo}"
            if chk not in st.session_state:
                st.session_state[chk] = (emo in st.session_state[agg_key])
            with sub_cols[i % 4]:
                st.checkbox(emo, key=chk)
        chosen_subs = [emo for emo in sub_candidates if
                       st.session_state.get(f"subchk_{page.get('page')}_{main_label}_{emo}", False)]
        st.session_state[agg_key] = chosen_subs
        page["labels"]["primary_emotion"] = main_label
        page["labels"]["secondary_emotions"] = chosen_subs
    else:
        page["labels"]["primary_emotion"] = None
        page["labels"]["secondary_emotions"] = []
        chosen_subs = []
        st.info("请先选择主情感。")

    trend_marks: List[str] = []
    current_main = main_label if main_label in EMOTIONS else None
    current_subs = chosen_subs if current_main else []

    if idx > 0 and current_main:
        prev = pages[idx - 1]
        overlap = compute_overlap_emotions(prev, current_main, current_subs)
        if overlap:
            st.markdown("**请选择趋势（+ / − / =）。该情感须在本页和上一页均出现，且至少在一页为主情感。**")
            existing = {(m[:-1]): m[-1] for m in (page["labels"].get("prev_trend_marks") or []) if len(m) >= 2}

            for emo in overlap:
                tkey = f"trend_{page.get('page')}_{emo}"
                if tkey not in st.session_state and emo in existing:
                    sign = existing[emo]
                    for k, v in TREND_CHOICES.items():
                        if v == sign:
                            st.session_state[tkey] = k
                            break

                opts = list(TREND_CHOICES.keys())
                if tkey in st.session_state and st.session_state[tkey] in opts:
                    t_idx = opts.index(st.session_state[tkey])
                else:
                    t_idx = None

                choice = st.radio(
                    f"「{emo}」趋势",
                    options=opts,
                    index=t_idx,
                    key=tkey,
                    horizontal=True
                )
                if choice in TREND_CHOICES:
                    trend_marks.append(f"{emo}{TREND_CHOICES[choice]}")
        else:
            st.info("与上一页没有符合条件的共同情感，无需标注趋势。")
    elif idx == 0:
        st.info("第1页无上一页，无需趋势标注。")

    st.write("")
    # 当前页实时同步到内存，避免趋势显示与校验不一致
    page["labels"]["primary_emotion"] = main_label if main_label in EMOTIONS else None
    page["labels"]["secondary_emotions"] = chosen_subs if main_label in EMOTIONS else []
    page["labels"]["prev_trend_marks"] = trend_marks if idx > 0 else []

    nav_c1, nav_c2, nav_c3, nav_c4 = st.columns([1, 1, 1, 1])

    with nav_c1:
        if st.button("⬅️ 上一页", disabled=(idx == 0), key="btn_prev_top"):
            # Allow backward navigation before validation.
            st.session_state.idx = max(0, idx - 1)
            st.rerun()

    with nav_c2:
        if st.button("➡️ 下一页", disabled=(idx >= N - 1), key="btn_next_top"):
            # Validate the current page before advancing.
            ok = check_current_page(idx, data)
            if ok:
                st.session_state.idx = min(N - 1, idx + 1)
                st.rerun()

    with nav_c3:
        jump_val = st.number_input(
            "页码",
            min_value=1,
            max_value=N,
            value=idx + 1,
            step=1,
            key=f"jump_{data.get('book_id', 'book')}",
            label_visibility="collapsed"
        )

    with nav_c4:
        if st.button("跳转", key="btn_jump"):
            target_idx = int(jump_val) - 1

            if target_idx < idx:
                # Allow jumps to earlier pages.
                st.session_state.idx = target_idx
                st.rerun()
            elif target_idx > idx:
                # Validate before moving forward.
                ok = check_current_page(idx, data)
                if ok:
                    st.session_state.idx = target_idx
                    st.rerun()
            else:
                # 跳到当前页：不做任何事
                pass

    if idx == N - 1:
        if st.button("💾 保存本书页级标注", key="btn_save_lastpage"):
            ok = check_current_page(idx, data)
            if ok:
                report = validate_all_pages_before_save(data)
                if report["missing_main"] or report["missing_trend"]:
                    if report["missing_main"]:
                        st.error("保存失败：以下页**缺少主情感** → " + ", ".join(map(str, report["missing_main"])))
                    if report["missing_trend"]:
                        st.error("保存失败：以下页**趋势标注缺失或与当前主次情感不一致** → " + ", ".join(
                            map(str, report["missing_trend"])))
                else:
                    try:
                        save_progress(data, stages=False)
                        st.success("页级标注已保存。阶段标注请在下方单独保存。")
                    except (OSError, ValueError) as exc:
                        st.error(f"无法保存。{exc}")

    st.divider()

# ===== 画廊式阶段标注 =====
st.subheader("画廊式阶段标注")

if "gallery_cols" not in st.session_state:
    st.session_state.gallery_cols = 4

# 选择连续页范围
rng = st.slider("选择连续页范围", 1, N, (max(1, idx+1), min(N, idx+5)), key="gallery_range")

# 顶部一行：意图标签 + 删除/添加/保存 + 右侧列数控制
row = st.columns([13, 1, 1, 1, 2])

with row[0]:
    st.markdown("<div style='font-size:0.84rem;color:#777;margin-bottom:2px;'>选择意图标签</div>", unsafe_allow_html=True)
    with st.container():
        st.markdown('<div class="intent-row">', unsafe_allow_html=True)
        gallery_intent = st.radio(
            "选择意图", INTENTS, index=0, key="gallery_intent_radio",
            horizontal=True, label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)

with row[1]:
    st.markdown('<div class="intent-actions">', unsafe_allow_html=True)
    if st.button("删除末段", key="btn_seg_del_one"):
        segs = data.get("intent_segments") or []
        if segs:
            segs = normalize_segments(segs, N)
            removed = segs.pop()
            data["intent_segments"] = segs
            st.toast(f"已删除：{removed['start_page']}–{removed['end_page']}：{removed['intent']}", icon="🗑️")
            st.rerun()
        else:
            st.toast("当前无阶段可删。", icon="ℹ️")

with row[2]:
    st.markdown('<div class="intent-actions">', unsafe_allow_html=True)
    if st.button("添加", key="btn_gallery_add"):
        a, b = int(rng[0]), int(rng[1])
        if b < a: a, b = b, a
        segs = data.get("intent_segments") or []
        if not check_no_overlap(segs, a, b):
            st.toast(f"添加失败：选择的页面范围 {a}–{b} 与已有阶段发生重叠。", icon="❌")
        else:
            segs.append({"start_page": a, "end_page": b, "intent": gallery_intent})
            data["intent_segments"] = normalize_segments(segs, N)
            st.toast("已添加阶段。", icon="✅")
            st.rerun()

with row[3]:
    st.markdown('<div class="intent-actions">', unsafe_allow_html=True)
    if st.button("保存", key="btn_seg_save"):
        segs = normalize_segments(data.get("intent_segments") or [], N)
        coverage = [i for seg in segs for i in range(seg["start_page"], seg["end_page"] + 1)]
        if coverage != list(range(1, N+1)):
            st.warning(f"阶段必须连续、无重叠，且完整覆盖第 1 至 {N} 页。已保存的标注未更改。")
        else:
            data["intent_segments"] = segs
            apply_intent_segments_to_pages(data)
            try:
                save_progress(data, stages=True)
                st.success("阶段和逐页意图已保存。页级情感标注请在末页单独保存。")
            except (OSError, ValueError) as exc:
                st.error(f"无法保存。{exc}")

# 右侧：当前列数 + ± 控制
with row[4]:
    cnt_col, minus_col, plus_col = st.columns([1.4, 0.6, 0.6])
    with cnt_col:
        st.caption("列数")
        st.markdown(
            f"<div style='border:1px solid #e6e6e6;border-radius:8px;padding:8px 10px;text-align:center;'>"
            f"{st.session_state.gallery_cols}</div>",
            unsafe_allow_html=True
        )
    with minus_col:
        st.markdown('<div class="gallery-controls">', unsafe_allow_html=True)
        if st.button("−", key="cols_minus"):
            st.session_state.gallery_cols = max(3, st.session_state.gallery_cols - 1)
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with plus_col:
        st.markdown('<div class="gallery-controls">', unsafe_allow_html=True)
        if st.button("＋", key="cols_plus"):
            st.session_state.gallery_cols = min(8, st.session_state.gallery_cols + 1)
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

# 设定列数
cols = int(st.session_state.gallery_cols)

# 渲染“当前阶段”
data["intent_segments"] = normalize_segments(data.get("intent_segments") or [], N)
segments = data["intent_segments"]
if segments:
    st.success("当前阶段：\n- " + "\n- ".join([f"{s['start_page']}–{s['end_page']}：{s['intent']}" for s in segments]))
else:
    st.info("当前暂无阶段。")

# ===== 画廊显示（固定高度 + 整卡描边 + 文本可滚动 + 显示“意图”）=====
selected_set = set(range(int(rng[0]), int(rng[1]) + 1))
rows = (N + cols - 1) // cols

for r in range(rows):
    col_objs = st.columns(cols)
    for c in range(cols):
        i = r * cols + c
        if i >= N: continue
        pg = pages[i]; ensure_labels_fields(pg)
        in_sel = (pg["page"] in selected_set)

        ipp = resolve_image_path(pg, base, picture_dir)
        b64 = thumb_base64(ipp) if ipp.is_file() else ""
        if b64:
            img_html = (
                "<img src='data:image/jpeg;base64," + b64 +
                "' style='height:170px; width:auto; display:block; margin:0 auto;' />"
            )
        else:
            img_html = (
                "<div style='height:170px;display:flex;align-items:center;justify-content:center;'>（无图）</div>"
            )

        raw_text = (pg.get("text", "") or "")
        flat_text = raw_text.replace("\n", " ")
        intent_badge = pg["labels"].get("intent_tag") or "—"
        border_css = "3px solid #10a37f" if in_sel else "1px solid #e6e6e6"

        box_html = (
            f"<div style=\"border:{border_css}; border-radius:10px; padding:8px;"
            f"height:340px; display:flex; flex-direction:column; gap:6px;\">"
              f"<div><strong>P{pg.get('page')}</strong></div>"
              f"<div>{img_html}</div>"
              f"<div style='font-size:0.85rem;color:#666;'>主：{pg['labels'].get('primary_emotion') or '—'}"
              f"｜副：{','.join(pg['labels'].get('secondary_emotions') or []) or '—'}"
              f"｜意图：{intent_badge}</div>"
              f"<div class='card-text'>{flat_text}</div>"
            f"</div>"
        )
        with col_objs[c]:
            st.markdown(box_html, unsafe_allow_html=True)
