# -*- coding: utf-8 -*-
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

from mosaic import step_c as C
from mosaic.runtime import check_prediction_artifact, check_information, check_spans, check_page_order
from scripts.common import intensity
from scripts.inference.run_mosaic import merge_stepB_stepC

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_FULL_MOSAIC_ROOT = REPO_ROOT / "results" / "mosaic" / "gpt-4o"
BOOKS_DIR_DEFAULT = str(REPO_ROOT / "data" / "books")
BOOK_GLOB_DEFAULT = "book_*.json"

EXPERIMENTS = {
    "A1": {
        "name": "A1__A_B_C_full",
        "reuse": ["stepA", "stepB", "stepC", "merged"],
        "run_from_step": None,
        "run_flags": [],
        "reuse_page_predictions": False,
    },
    "A2": {
        "name": "A2__w_o_stepA",
        "reuse": [],
        "run_from_step": "stepB",
        "run_flags": [
            "--skip-stepA-run",
            "--disable-stepA-input-stepB",
            "--disable-stepA-input-stepC",
            "--inject-page-text-stepB",
            "--inject-page-images-stepB",
        ],
        "reuse_page_predictions": False,
    },
    "A3": {
        "name": "A3__A_fixed_window_C",
        "reuse": ["stepA"],
        "run_from_step": "stepC",
        "run_flags": [
            "--skip-stepB-run",
            "--disable-stepB-input-stepC",
            "--chunk-mode-stepC", "fixed_windows",
        ],
        "reuse_page_predictions": False,
    },
    "A4": {
        "name": "A4__A_fixed_count_C",
        "reuse": ["stepA"],
        "run_from_step": "stepC",
        "run_flags": [
            "--skip-stepB-run",
            "--disable-stepB-input-stepC",
            "--chunk-mode-stepC", "fixed_count",
        ],
        "reuse_page_predictions": False,
    },
    "A5": {
        "name": "A5__count_matched_C", "reuse": ["stepA", "stepB"],
        "run_from_step": "stepC", "run_flags": [], "reuse_page_predictions": False,
    },
    "A6": {
        "name": "A6__oracle_boundaries_C", "reuse": ["stepA"],
        "run_from_step": "stepC", "run_flags": [], "reuse_page_predictions": False,
    },
    "A7": {
        "name": "A7__A_full_book_C",
        "reuse": ["stepA"],
        "run_from_step": "stepC",
        "run_flags": [
            "--skip-stepB-run",
            "--disable-stepB-input-stepC",
            "--chunk-mode-stepC", "whole_book",
        ],
        "reuse_page_predictions": False,
    },
    "B2": {
        "name": "B2__w_o_summary_context",
        "reuse": ["stepA"],
        "run_from_step": "stepB",
        "run_flags": [
            "--skip-stepC-run",
            "--no-book-summary-stepB",
            "--no-page-summaries-stepB",
        ],
        "reuse_page_predictions": True,
    },
    "B3": {
        "name": "B3__w_o_evidence_cues",
        "reuse": ["stepA"],
        "run_from_step": "stepB",
        "run_flags": [
            "--skip-stepC-run",
            "--no-s1-text-cues-stepB",
            "--no-s1-visual-cues-stepB",
        ],
        "reuse_page_predictions": True,
    },
    "B4": {
        "name": "B4__w_o_emotion_candidates",
        "reuse": ["stepA"],
        "run_from_step": "stepB",
        "run_flags": [
            "--skip-stepC-run",
            "--no-s1-candidates-stepB",
        ],
        "reuse_page_predictions": True,
    },
    "B5": {
        "name": "B5__w_o_rationale_output",
        "reuse": ["stepA"],
        "run_from_step": "stepB",
        "run_flags": [
            "--skip-stepC-run",
            "--no-rationale-output-stepB",
        ],
        "reuse_page_predictions": True,
    },
    "C2": {
        "name": "C2__w_o_evidence_cues",
        "reuse": ["stepA", "stepB"],
        "run_from_step": "stepC",
        "run_flags": [
            "--no-inject-book-summary-stepC",
            "--no-inject-s1-summary-stepC",
            "--no-inject-s1-text-cues-stepC",
            "--no-inject-s1-visual-cues-stepC",
        ],
        "reuse_page_predictions": False,
    },
    "C3": {
        "name": "C3__w_o_anchor_hint",
        "reuse": ["stepA", "stepB"],
        "run_from_step": "stepC",
        "run_flags": [
            "--no-inject-book-summary-stepC",
            "--no-inject-s1-summary-stepC",
        ],
        "reuse_page_predictions": False,
    },
    "C4": {
        "name": "C4__w_o_evidence_and_anchor",
        "reuse": ["stepA", "stepB"],
        "run_from_step": "stepC",
        "run_flags": [
            "--no-inject-book-summary-stepC",
            "--no-inject-s1-summary-stepC",
            "--no-inject-s1-text-cues-stepC",
            "--no-inject-s1-visual-cues-stepC",
        ],
        "reuse_page_predictions": False,
    },
}

def _split_specs(book_glob: str) -> List[str]:
    s = (book_glob or "").strip()
    if not s:
        return []
    parts = re.split(r"[,\s，、]+", s)
    return [p for p in parts if p]

def _expand_specs(books_dir: Path, spec: str) -> List[Path]:
    spec = spec.strip()

    if any(ch in spec for ch in "*?[]"):
        return sorted(books_dir.glob(spec))

    if "-" in spec:
        left, right = spec.rsplit("-", 1)
        left = left.strip()
        right = right.strip()

        left_stripped = re.sub(r"\.(json|JSON)$", "", left)
        right_stripped = re.sub(r"\.(json|JSON)$", "", right)

        mL = re.search(r"(\d+)$", left_stripped)
        mR = re.search(r"(\d+)$", right_stripped)
        if mL and mR:
            s_num, e_num = mL.group(1), mR.group(1)
            a, b = int(s_num), int(e_num)
            if a > b:
                a, b = b, a

            prefixL = left_stripped[:mL.start(1)]
            prefixR = right_stripped[:mR.start(1)]
            common_prefix = os.path.commonprefix([prefixL, prefixR]) if prefixL != prefixR else prefixL
            width = max(len(s_num), len(e_num))

            out = []
            seen = set()
            for i in range(a, b + 1):
                names = [
                    f"{common_prefix}{i}.json",
                    f"{common_prefix}{i}.JSON",
                    f"{common_prefix}{i:0{width}d}.json",
                    f"{common_prefix}{i:0{width}d}.JSON",
                ]
                found = False
                for n in names:
                    p = books_dir / n
                    if p.exists() and p not in seen:
                        out.append(p)
                        seen.add(p)
                        found = True
                        break
                if not found:
                    pass
            return sorted(out, key=lambda x: x.name)

    tried = [spec] if spec.lower().endswith(".json") else [spec, f"{spec}.json", f"{spec}.JSON"]
    for name in tried:
        p = books_dir / name
        if p.exists():
            return [p]
    return []

def resolve_books(books_dir: Path, book_glob: str, batch_limit: int) -> List[Path]:
    specs = _split_specs(book_glob)
    files = []
    seen = set()
    for sp in specs:
        for p in _expand_specs(books_dir, sp):
            if p not in seen:
                files.append(p)
                seen.add(p)
    files = sorted(files, key=lambda x: x.name)
    if batch_limit and batch_limit > 0:
        files = files[:batch_limit]
    return files

def safe_link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        if dst.read_bytes() == src.read_bytes():
            return
        raise ValueError(f"Reused file differs from the selected full run: {dst}")
    try:
        os.symlink(src.resolve(), dst)
    except Exception:
        shutil.copy2(src, dst)

def copy_matching_debug(src_dir: Path, dst_dir: Path, prefix: str):
    if not src_dir.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.glob(f"{prefix}*"):
        safe_link_or_copy(p, dst_dir / p.name)

def materialize_reuse(base_root: Path, out_root: Path, book_ids: List[str], steps: List[str]):
    finals_src = base_root / "finals"
    merged_src = base_root / "merged"
    debug_src = base_root / "debug"

    finals_dst = out_root / "finals"
    merged_dst = out_root / "merged"
    debug_dst = out_root / "debug"

    for book_id in book_ids:
        if "stepA" in steps:
            p = finals_src / f"{book_id}_STEPA_information.json"
            if p.exists():
                safe_link_or_copy(p, finals_dst / p.name)
            copy_matching_debug(debug_src / "stepA", debug_dst / "stepA", f"{book_id}_STEPA_")

        if "stepB" in steps:
            p = finals_src / f"{book_id}_STEPB_segments.json"
            if p.exists():
                safe_link_or_copy(p, finals_dst / p.name)
            copy_matching_debug(debug_src / "stepB", debug_dst / "stepB", f"{book_id}_STEPB_")

        if "stepC" in steps:
            p = finals_src / f"{book_id}_STEPC_emotions.json"
            if p.exists():
                check_prediction_artifact(read(p), p)
                safe_link_or_copy(p, finals_dst / p.name)
            copy_matching_debug(debug_src / "stepC", debug_dst / "stepC", f"{book_id}_STEPC_")

        if "merged" in steps:
            p = merged_src / f"{book_id}_MOSAIC_merged.json"
            if p.exists():
                check_prediction_artifact(read(p), p)
                safe_link_or_copy(p, merged_dst / p.name)

def merge_stages_with_reused_pages(base_root: Path, out_root: Path, book_ids: List[str]):
    base_merged_root = base_root / "merged"
    stepb_root = out_root / "finals"
    merged_root = out_root / "merged"
    merged_root.mkdir(parents=True, exist_ok=True)

    for book_id in book_ids:
        base_merged_path = base_merged_root / f"{book_id}_MOSAIC_merged.json"
        stepb_path = stepb_root / f"{book_id}_STEPB_segments.json"
        if not base_merged_path.exists() or not stepb_path.exists():
            raise FileNotFoundError(f"{book_id}: missing A1 pages or Step B stages")

        base_merged = json.loads(base_merged_path.read_text(encoding="utf-8"))
        check_prediction_artifact(base_merged, base_merged_path)
        stepb = json.loads(stepb_path.read_text(encoding="utf-8"))
        segments = [{k: seg[k] for k in ("start", "end", "intent")}
                    for seg in stepb.get("segments", [])]

        pages = base_merged.get("pages") or []
        check_spans(segments, len(pages))
        for pg in pages:
            p = int(pg.get("page", 0))
            tag = ""
            for seg in segments:
                a, b = int(seg.get("start", 0)), int(seg.get("end", 0))
                if a <= p <= b:
                    tag = str(seg.get("intent") or "")
                    break
            pg["intent_tag"] = tag

        merged = {
            "book_id": base_merged.get("book_id") or book_id,
            "intent_segments": segments,
            "pages": pages,
            "meta": {
                "evaluation_scope": "stages_only",
                "page_prediction_source": "A1",
                "stepB": {"path": str(stepb_path)},
                "emotion_pages_reused_from": str(base_merged_path),
            },
        }
        (merged_root / f"{book_id}_MOSAIC_merged.json").write_text(
            json.dumps(merged, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True, choices=sorted([*EXPERIMENTS, "B1", "C1"]))

    ap.add_argument("--full-mosaic-root")
    ap.add_argument("--annotations-dir", type=Path, default=REPO_ROOT / "data/annotations")
    ap.add_argument("--model-stepA", default="gpt-4o")
    ap.add_argument("--model-stepB")
    ap.add_argument("--model-stepC")

    ap.add_argument("--books-dir", default=BOOKS_DIR_DEFAULT)
    ap.add_argument("--book-glob", default=BOOK_GLOB_DEFAULT)
    ap.add_argument("--batch-limit", type=int, default=0)

    ap.add_argument("--window-size-stepC", type=int, default=4, help="仅 A3 fixed-window 使用")
    ap.add_argument("--dump-payload", action="store_true", help="保存请求预览")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reuse-existing", action="store_true")
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--text-verbosity", default=None)

    ap.add_argument("--dry-run-stepC", action="store_true", help="Preview window inputs without inference")
    args = ap.parse_args()

    if args.exp_id in ("B1", "C1"):
        args.exp_id = "A1"
    args.model_stepB = args.model_stepB or args.model_stepA
    args.model_stepC = args.model_stepC or args.model_stepA
    if len({args.model_stepA, args.model_stepB, args.model_stepC}) != 1:
        ap.error("Paper ablations require the same backbone in all three steps")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.model_stepA):
        ap.error("Supply a model alias without path separators")
    if args.exp_id == "A3" and args.window_size_stepC != 4:
        ap.error("A3 uses a four-page window")
    exp = EXPERIMENTS[args.exp_id]

    full_mosaic_root = Path(args.full_mosaic_root or BASE_FULL_MOSAIC_ROOT.parent / args.model_stepA)
    if exp["reuse"] and not args.dry_run_stepC and not full_mosaic_root.is_dir():
        raise RuntimeError(f"full MOSAIC 根目录不存在：{full_mosaic_root}")

    # Derive the output tag from the selected backbone configuration.
    out_tag = args.model_stepA

    out_root = REPO_ROOT / "results" / "ablation" / exp["name"] / out_tag
    preview = args.dry_run_stepC
    if preview and (exp["run_from_step"] is None or "--skip-stepC-run" in exp["run_flags"]):
        ap.error("This configuration does not execute Step C")
    if not preview:
        out_root.mkdir(parents=True, exist_ok=True)

    books = resolve_books(Path(args.books_dir), args.book_glob, args.batch_limit)
    if not books:
        raise RuntimeError("没有匹配到任何 books。")
    book_ids = [p.stem for p in books]

    for book in books:
        check_reuse(book, full_mosaic_root, exp, args, preview)
    if not preview and not args.force and args.reuse_existing:
        for book in books:
            end = "STEPB_segments" if exp["reuse_page_predictions"] else "STEPC_emotions"
            cached = out_root / "finals" / f"{book.stem}_{end}.json"
            if exp["run_from_step"] and cached.is_file():
                upstream = [book]
                if "stepA" in exp["reuse"]:
                    upstream.append(full_mosaic_root/"finals"/f"{book.stem}_STEPA_information.json")
                if "stepB" in exp["reuse"]:
                    upstream.append(full_mosaic_root/"finals"/f"{book.stem}_STEPB_segments.json")
                if args.exp_id == "A6":
                    upstream.append(args.annotations_dir / f"{book.stem}_annotated.json")
                if any(path.stat().st_mtime_ns > cached.stat().st_mtime_ns for path in upstream):
                    raise ValueError(f"{book.stem}: input changed, rerun with --force")
    if not preview and args.exp_id not in ("A5", "A6"):
        materialize_reuse(full_mosaic_root, out_root, book_ids, exp["reuse"])

    # Record the effective settings for this run.
    plan = {
        "exp_id": args.exp_id,
        "exp_name": exp["name"],
        "base_full_root": str(full_mosaic_root),
        "out_root": str(out_root),
        "book_glob": args.book_glob,
        "batch_limit": args.batch_limit,
        "book_ids": book_ids,
        "reuse_steps": exp["reuse"],
        "run_from_step": exp["run_from_step"],
        "run_flags": exp["run_flags"],
        "dump_payload": bool(args.dump_payload),
        "window_size_stepC": args.window_size_stepC,
        "model_stepA": args.model_stepA,
        "model_stepB": args.model_stepB,
        "model_stepC": args.model_stepC,
    }
    if args.exp_id != "A3":
        plan.pop("window_size_stepC")
    if args.exp_id == "A4":
        plan["window_count_stepC"] = C.FIXED_WINDOW_COUNT
    if args.exp_id in ("A5", "A6"):
        rows = window_plan(books, args.exp_id, full_mosaic_root, args.annotations_dir)
        plan["windows"] = {r["book"]: r[args.exp_id] for r in rows}
    if not preview:
        (out_root / "ablation_plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if args.exp_id in ("A5", "A6"):
        for row in rows:
            run_window(row, args.exp_id, root=out_root, model=args.model_stepC,
                       preview=preview, dump=args.dump_payload, reuse=args.reuse_existing and not args.force)
        return

    # The full reference uses existing predictions.
    if exp["run_from_step"] is None:
        print(f"✅ {args.exp_id} 仅复用已有完整结果，无需模型调用：{out_root}")
        return


    will_run_stepC = ("--skip-stepC-run" not in exp["run_flags"])


    # Shared Step C settings for the ablation variants.
    stepC_base_flags = [
        "--no-include-prompt-head-stepC",
        "--no-anchor-images-stepC",
        "--no-anchor-s1-cues-stepC",
        "--no-inject-s1-candidates-stepC",
    ]
    if will_run_stepC and args.exp_id in {"C3", "C4", "A7"}:
        stepC_base_flags.append("--no-include-anchor-hint-stepC")

    # Launch only the stages required for this configuration.
    cmd = [
        sys.executable, "-m", "scripts.inference.run_mosaic",
        "--books-dir", args.books_dir,
        "--book-glob", args.book_glob,
        "--batch-limit", str(args.batch_limit),
        "--out-root", str(out_root),
        "--from-step", exp["run_from_step"],

        "--model-stepA", args.model_stepA,
        "--model-stepB", args.model_stepB,
        "--model-stepC", args.model_stepC,

        "--image-detail-stepA", "auto",
        "--max-image-side-stepA", "512",

        "--image-detail-stepB", "auto",
        "--max-image-side-stepB", "512",
        "--max-retries-stepB", "2",

        "--image-detail-stepC", "auto",
        "--max-image-side-stepC", "512",
        "--max-retries-stepC", "3" if args.exp_id == "A4" else "2",

        # Pass page text and Step A cues in reading order.
        "--inject-page-text-stepB",
        "--inline-stepA-per-page-stepB",
    ] + stepC_base_flags

    if args.reuse_existing:
        cmd.append("--reuse-existing")
    if args.force:
        cmd.append("--force")
    if args.reasoning_effort:
        cmd += ["--reasoning-effort", args.reasoning_effort]
    if args.text_verbosity:
        cmd += ["--text-verbosity", args.text_verbosity]

    # Save request previews only for stages that run.
    if args.dump_payload:
        if exp["run_from_step"] == "stepA" and "--skip-stepA-run" not in exp["run_flags"]:
            cmd.append("--dump-stepA-payload")

        if exp["run_from_step"] in {"stepA", "stepB"} and "--skip-stepB-run" not in exp["run_flags"]:
            cmd.append("--dump-stepB-payload")

        if exp["run_from_step"] in {"stepA", "stepB", "stepC"} and will_run_stepC:
            cmd.append("--dump-stepC-payload")


    cmd += exp["run_flags"]
    if args.exp_id in {"C2", "C3", "C4"}:
        cmd.append("--pages-and-trends-only")


    if args.exp_id == "A3":
        cmd += ["--window-size-stepC", str(args.window_size_stepC)]

    if preview:
        source = out_root if args.exp_id == "A2" else full_mosaic_root
        if args.exp_id == "A2" and any(not (source/"finals"/f"{k}_STEPB_segments.json").is_file() for k in book_ids):
            ap.error("A2 previews require A2 stages. Full-run boundaries cannot be substituted.")
        cmd += ["--preview-input-root", str(source)]
        cmd.append("--dry-run-stepC")

    print("🟢 RUN:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # B2–B5 assess stages only. Page scores are reused from A1.
    if exp["reuse_page_predictions"]:
        merge_stages_with_reused_pages(full_mosaic_root, out_root, book_ids)
        print(f"✅ {args.exp_id} 复用 A1 页面预测，仅评估阶段指标：{out_root / 'merged'}")

# Uniform windows and reference boundaries.

PARAMS = dict(max_image_side_stepC=512, image_detail_stepC='auto',
              include_anchor_hint=True, include_anchor_images=False, include_anchor_s1_cues=False,
              inject_book_summary=False, inject_s1_summary=False, inject_s1_candidates=False,
              inject_s1_text_cues=True, inject_s1_visual_cues=True, include_prompt_head=False,
              allow_missing_images=False, max_retries_stepC=3, include_window_intent=False)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n', encoding='utf8')
    temp.replace(path)

def signature(book):
    return book['title'],tuple((p['text'] or '').strip() for p in book['pages'])

def windows(seg):
    return [[s,e] for s,e,_ in C._merge_short_stepb_chunks([(a,b,'') for a,b in seg])]

def pages(w):
    return [i for a,b in w for i in range(a,b+1)]

def check_reuse(book, base, exp, args, preview):
    """Require the correct book and backbone before reusing any full-run outputs."""
    key = book.stem
    n = len(read(book)["pages"])
    files = {
        "stepA": base/"finals"/f"{key}_STEPA_information.json",
        "stepB": base/"finals"/f"{key}_STEPB_segments.json",
        "stepC": base/"finals"/f"{key}_STEPC_emotions.json",
        "merged": base/"merged"/f"{key}_MOSAIC_merged.json",
    }
    required = list(exp["reuse"])
    if exp["reuse_page_predictions"]:
        required.append("merged")
    for stage in required:
        path = files[stage]
        if preview and stage == "stepA" and not path.exists() and args.exp_id in ("A3", "A4", "A7"):
            print(f"{key}: layout preview only, no Step A evidence")
            continue
        obj = read(path)
        if obj.get("book_id") != key:
            raise ValueError(f"Wrong book in {path}")
        actual = obj.get("model") or obj.get("meta", {}).get("model")
        if actual and actual != args.model_stepA:
            raise ValueError(f"Backbone mismatch in {path}")
        if stage == "stepA":
            check_information(obj, n)
        elif stage == "stepB":
            check_spans(obj["segments"], n)
        else:
            check_prediction_artifact(obj, path)
            scores = obj["scores"] if stage == "stepC" else [
                dict(page=x["page"], emotions=x["emotion_intensity"]) for x in obj["pages"]]
            intensity({"pages": scores}, n, emotion_only=True)


def window_plan(books, arm, base, annotations):
    """A5 uses the effective predicted count. A6 reads only the reference spans for inference."""
    rows = []
    for f in books:
        k = f.stem
        b = read(f)
        check_page_order(b["pages"], k)
        n = len(b["pages"])
        if arm == "A5":
            pred = read(base / "finals" / f"{k}_STEPB_segments.json")
            check_spans(pred["segments"], n)
            w = windows([[s["start"], s["end"]] for s in pred["segments"]])
            spans = C.uniform_spans(n, len(w))
        elif arm == "A6":
            g = read(annotations / f"{k}_annotated.json")
            if g["book_id"] != k or signature(g) != signature(b):
                raise ValueError(f"{k}: reference text or book ID mismatch")
            check_page_order(g["pages"], k)
            seg = [dict(start=s["start_page"], end=s["end_page"]) for s in g["intent_segments"]]
            check_spans(seg, n)
            spans = windows([[s["start"], s["end"]] for s in seg])
        else:
            raise ValueError(arm)
        if pages(spans) != list(range(1, n + 1)) or windows(spans) != spans:
            raise ValueError(f"{k}: invalid scoring windows")
        rows.append(dict(book=k, n=n, path=f, evidence=base/"finals"/f"{k}_STEPA_information.json",
                         **{arm: spans}))
    return rows


def validate(rows,lo,hi):
    if [x['page'] for x in rows]!=list(range(lo,hi+1)): raise ValueError('invalid page coverage')
    if not all(set(x['emotions'])==set(C.EMOS) and all(type(i) is int and 0<=i<=5 for i in x['emotions'].values()) for x in rows):
        raise ValueError('invalid emotion vector')

def run_window(row, arm, *, root, model, preview, dump, reuse):
    k, spans = row["book"], row[arm]
    final = root / "finals" / f"{k}_STEPC_emotions.json"
    # Never send a reference intent, a stage rationale, or a reference score.
    boundaries = {"segments": [{"start": a, "end": b} for a, b in spans]}
    if not preview and (REPO_ROOT / "STOP_ALL").exists():
        raise RuntimeError("STOP_ALL")
    if not preview and reuse and final.is_file():
        res = read(final)
        check_prediction_artifact(res, final)
        if (res.get("model"), res.get("book_id"), res["meta"].get("scoring_windows")) != (model, k, spans):
            raise ValueError(f"{k}: incompatible cached windows, rerun with --force")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "boundaries.json"
            save(inp, boundaries)
            res = C.run_step_c(row["path"], row["evidence"], inp, model=model,
                               out_dir=final.parent, out_dir_debug=root/"debug"/"stepC",
                               dump_payload=dump, dry_run=preview, **PARAMS)
        if preview:
            if res.get("windows") != len(spans):
                raise ValueError(f"{k}: incomplete window preview")
            return
        if "scores" not in res or res["meta"]["chunks_used"] != len(spans):
            raise ValueError(f"{k}: Step C did not complete")
        res["meta"].update(scoring_windows=spans, ablation=arm)
        save(final, res)
    validate(res["scores"], 1, row["n"])
    merged = merge_stepB_stepC(final)
    merged["meta"]["evaluation_scope"] = "pages_and_trends"
    save(root/"merged"/f"{k}_MOSAIC_merged.json", merged)


if __name__ == "__main__":
    main()
