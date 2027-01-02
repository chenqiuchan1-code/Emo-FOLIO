import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class EvaluationPipelineTest(unittest.TestCase):
    def test_postprocess_and_evaluate_smoke(self):
        book = json.loads((REPO_ROOT / "data/books/book_1.json").read_text(encoding="utf-8"))
        pages = []
        for row in book["pages"]:
            page = int(row["page"])
            pages.append({
                "page": page,
                "emotion_intensity": {
                    "快乐": page % 6,
                    "悲伤": 0,
                    "恐惧": 0,
                    "愤怒": 0,
                    "惊讶": 0,
                    "平静": 2,
                    "好奇": 3,
                },
                "intent_tag": "信息传递",
            })

        raw = {
            "book_id": "book_1",
            "intent_segments": [{
                "start_page": 1,
                "end_page": len(pages),
                "intent": "信息传递",
            }],
            "pages": pages,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            post_dir = root / "post"
            eval_dir = root / "eval"
            raw_dir.mkdir()
            (raw_dir / "book_1_MOSAIC_merged.json").write_text(
                json.dumps(raw, ensure_ascii=False), encoding="utf-8"
            )

            subprocess.run([
                sys.executable, "-m", "scripts.evaluation.postprocess",
                "--in_dir", str(raw_dir),
                "--out_dir", str(post_dir),
                "--secondary_threshold", "1",
            ], cwd=REPO_ROOT, check=True, capture_output=True, text=True)

            normalized = json.loads(
                (post_dir / "book_1_MOSAIC_merged_normalized.json").read_text(encoding="utf-8")
            )
            # Trends are derived from intensity differences for all emotions;
            # the evaluator subsequently selects the gold-anchored categories.
            self.assertEqual(len(normalized["pages"][1]["prev_trend_marks"]), 7)

            subprocess.run([
                sys.executable, "-m", "scripts.evaluation.evaluate",
                "--gold_dir", str(REPO_ROOT / "data/annotations"),
                "--pred_dir", str(post_dir),
                "--out_dir", str(eval_dir),
            ], cwd=REPO_ROOT, check=True, capture_output=True, text=True)

            self.assertTrue((eval_dir / "overall_summary.csv").exists())

    def test_step_c_preview_isolated_from_predictions(self):
        from unittest.mock import patch
        from mosaic import step_c
        from scripts.inference.run_mosaic import _should_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            book = REPO_ROOT / "data/books/book_1.json"
            debug = root / "debug"
            final = root / "finals" / "book_1_STEPC_emotions.json"
            with patch.object(step_c, "make_client_for_model") as client, \
                    patch.object(step_c, "save_run_status") as status:
                result = step_c.run_step_c(
                    book, None, None, chunk_mode="fixed_count", dry_run=True,
                    out_dir=final.parent, out_dir_debug=debug, reuse_existing_windows=True,
                )
                client.assert_not_called()
                status.assert_not_called()
            self.assertTrue(result["dry_run"])
            previews = list((debug / "previews" / book.stem).glob("*_payload_preview.json"))
            self.assertEqual(len(previews), 4)
            self.assertTrue(all(json.loads(f.read_text())["dry_run"] for f in previews))
            self.assertEqual(set(previews), {p for p in root.rglob("*") if p.is_file()})
            self.assertTrue(_should_run("stepC", "stepC", False, True, final))

    def test_preview_and_unverified_cache_are_rejected(self):
        from mosaic.runtime import check_prediction_artifact

        path = Path("book_1_STEPC_emotions.json")
        with self.assertRaises(ValueError):
            check_prediction_artifact({"dry_run": True}, path)
        cached = {"scores": [{"page": 1, "emotions": {"快乐": 0}}]}
        with self.assertRaises(ValueError):
            check_prediction_artifact(cached, path)
        cached["meta"] = {"source": "model"}
        check_prediction_artifact(cached, path)

    def test_missing_example_id_is_derived_from_filename(self):
        from scripts.evaluation.postprocess import process_file

        sample = REPO_ROOT / "examples/book_1/gpt-4o/e2e"
        raw = sample / "raw/book_1_WHOLE.txt"
        normalized = "book_1_WHOLE_normalized.json"
        with tempfile.TemporaryDirectory() as tmp:
            process_file(raw, Path(tmp), secondary_threshold=1)
            output = (Path(tmp) / normalized).read_bytes()
            self.assertEqual(json.loads(output)["book_id"], "book_1")
            self.assertEqual(output, (sample / "postprocessed" / normalized).read_bytes())

    def test_fixed_count_keeps_short_windows(self):
        from mosaic.step_c import uniform_spans

        self.assertEqual(uniform_spans(10, 4), [[1, 3], [4, 5], [6, 8], [9, 10]])
        self.assertEqual(uniform_spans(11, 4), [[1, 3], [4, 6], [7, 8], [9, 11]])


    def test_information_requires_real_page_records(self):
        from mosaic.step_a import parse_stepA_txt

        raw = ("==BOOK_SUMMARY==\n概要\n==PAGE_SUMMARIES==\n"
               "# 第1页\n语义摘要：开始\n候选情感：快乐、好奇、平静\n"
               "文本线索：开始\n图像线索：笑脸\n==END==")
        self.assertEqual(len(parse_stepA_txt(raw, "book_1", 1)["page_summaries"]), 1)
        with self.assertRaises(ValueError):
            parse_stepA_txt(raw, "book_1", 2)

    def test_stages_cover_book_and_keep_rationale_out_of_scores(self):
        from mosaic.runtime import check_spans
        from mosaic.step_b import parse_segments
        from mosaic.step_c import EMOS
        from scripts.inference.run_mosaic import merge_stepB_stepC

        segments = parse_segments(
            "==SEGMENTS==\n# 段1\n起止页：1\n意图：安抚\n依据：平静。\n==END==",
            with_rationale=True,
        )
        self.assertEqual(segments[0]["rationale"], "平静。")
        check_spans(segments, 1)
        for spans in ([], segments, segments * 2, [{"start": 2, "end": 1}]):
            with self.assertRaises(ValueError):
                check_spans(spans, 2)
        with tempfile.TemporaryDirectory() as tmp:
            b, c = Path(tmp) / "b.json", Path(tmp) / "c.json"
            b.write_text(json.dumps({"segments": segments}), encoding="utf-8")
            row = {"page": 1, "emotions": dict.fromkeys(EMOS, 1)}
            c.write_text(json.dumps({"scores": [row]}), encoding="utf-8")
            merged = merge_stepB_stepC(c, b)
            self.assertEqual(merged["intent_segments"], [{"start": 1, "end": 1, "intent": "安抚"}])

    def test_short_window_merge_policy(self):
        from mosaic.step_c import _merge_short_stepb_chunks

        def spans(lengths):
            k = 1
            parts = []
            for n in lengths:
                parts.append((k, k+n-1, ""))
                k += n
            return [(a, b) for a, b, _ in _merge_short_stepb_chunks(parts)]

        self.assertEqual(spans([1, 2, 4, 2]), [(1, 3), (4, 9)])
        self.assertEqual(spans([3, 2, 3]), [(1, 3), (4, 8)])
        self.assertEqual(spans([3, 1, 5]), [(1, 4), (5, 9)])
        self.assertEqual(spans([2]), [(1, 2)])

    def test_window_has_only_requested_pages_and_seven_integer_scores(self):
        from mosaic.step_c import EMOS, checked_window

        one = "第1页：" + "，".join(e + "=0" for e in EMOS)
        two = one.replace("第1页", "第2页")
        self.assertEqual(len(checked_window(one + "\n" + two, 1, 2)), 2)
        for raw in (two, one + "\n" + one, one + "\n" + two, one.rsplit("，", 1)[0],
                    one.replace("快乐=0", "快乐=10"), one.replace("快乐=0", "快乐=1.2"),
                    "1\n快乐 1"):
            with self.assertRaises(ValueError):
                checked_window(raw, 1, 1)

    def test_strict_ids_and_coverage(self):
        from scripts.evaluation.evaluate import book_key, index_books
        from scripts.evaluation.postprocess import normalize_one_json
        from scripts.common import EMOS

        self.assertNotEqual(book_key(Path("book_1_annotated.json"), {}),
                            book_key(Path("book_10_MOSAIC_merged_normalized.json"), {}))
        with self.assertRaises(ValueError):
            book_key(Path("book_1_WHOLE.txt"), {"book_id": "book_10"})
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / f"book_1_{name}.json" for name in ("a", "b")]
            for path in files:
                path.write_text("{}")
            with self.assertRaises(ValueError):
                index_books(files)
        row = dict(page=1, emotions=dict.fromkeys(EMOS, 0))
        for rows in ([row, row], [row, dict(row, page=3)], [dict(row, emotions={})],
                     [dict(row, emotions=dict(row["emotions"], 快乐=6))]):
            with self.assertRaises(ValueError):
                normalize_one_json({"pages": rows, "meta": {"evaluation_scope": "pages_and_trends"}}, 1)

    def test_hand_scored_book(self):
        from scripts.common import EMOS
        from scripts.evaluation.evaluate import evaluate_pair
        from scripts.evaluation.postprocess import normalize_one_json

        def labels(main, secondary, trend, intent):
            return dict(primary_emotion=main, secondary_emotions=secondary,
                        prev_trend_marks=trend, intent_tag=intent)

        def seg(a, b, intent):
            return dict(start_page=a, end_page=b, intent=intent)

        gold = dict(book_id="book_1", pages=[
            dict(page=1, labels=labels("快乐", ["悲伤", "好奇"], [], "逗趣")),
            dict(page=2, labels=labels("悲伤", ["快乐", "好奇"], ["快乐-", "悲伤+", "好奇+"], "逗趣")),
            dict(page=3, labels=labels("快乐", ["悲伤"], ["快乐=", "悲伤-"], "安抚"))],
            intent_segments=[seg(1, 2, "逗趣"), seg(3, 3, "安抚")])
        raw = dict(book_id="book_1", pages=[
            dict(page=i, emotions=dict(dict.fromkeys(EMOS, 0), 快乐=j, 悲伤=s, 好奇=c))
            for i, (j, s, c) in enumerate([(3, 3, 1), (2, 2, 0), (0, 0, 0)], 1)],
            intent_segments=[seg(1, 1, "逗趣"), seg(2, 2, "安抚"), seg(3, 3, "安抚")])
        pred = normalize_one_json(raw, 1)
        self.assertEqual(pred["pages"][0]["primary_candidates"], ["快乐", "悲伤"])
        self.assertEqual(pred["pages"][2]["primary_candidates"], [])
        self.assertEqual(len(pred["intent_segments"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            g = Path(tmp) / "book_1_annotated.json"
            p = Path(tmp) / "book_1_normalized.json"
            g.write_text(json.dumps(gold))
            p.write_text(json.dumps(pred))
            metrics = evaluate_pair(g, p)[0]
            for key, expected in {
                "primary_accuracy": 2/3, "multilabel_micro_precision": 1,
                "multilabel_micro_recall": 5/8, "multilabel_micro_f1": 10/13,
                "trend_gold_micro_acc": 2/3, "segments_micro_f1": 1,
                "boundary_f1": 1/2, "intent_tag_accuracy": 2/3,
            }.items():
                self.assertAlmostEqual(metrics[key], expected, msg=key)
            self.assertEqual(metrics["trend_gold_total_marks_noeq"], 3)
            self.assertEqual(evaluate_pair(g, p, boundary_tol=1)[0]["boundary_f1"], 1)
            self.assertEqual(evaluate_pair(g, p, seg_iou_thresh=0.51)[0]["segments_micro_f1"], 0)
            for scope, key in [("stages_only", "primary_accuracy"), ("pages_and_trends", "boundary_f1")]:
                p.write_text(json.dumps(dict(pred, evaluation_scope=scope)))
                self.assertIsNone(evaluate_pair(g, p)[0][key])
            for pg in gold["pages"][1:]:
                pg["labels"]["prev_trend_marks"] = ["快乐="]
            g.write_text(json.dumps(gold))
            self.assertIsNone(evaluate_pair(g, p)[0]["trend_gold_micro_acc"])

    def test_window_count_and_reference_are_independent(self):
        from scripts.inference.run_ablation import window_plan
        from mosaic.step_c import _make_fixed_chunks

        self.assertEqual([(a, b) for a, b, _ in _make_fixed_chunks(10, 4)], [(1, 4), (5, 10)])
        self.assertEqual([(a, b) for a, b, _ in _make_fixed_chunks(11, 4)], [(1, 4), (5, 8), (9, 11)])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "finals").mkdir()
            book = REPO_ROOT / "data/books/book_1.json"
            pred = base / "finals/book_1_STEPB_segments.json"
            pred.write_text(json.dumps({"segments": [{"start": 1, "end": 2},
                                                      {"start": 3, "end": 6},
                                                      {"start": 7, "end": 20}]}))
            self.assertEqual(window_plan([book], "A5", base, base / "absent")[0]["A5"], [[1, 10], [11, 20]])
            pred.unlink()
            oracle = window_plan([book], "A6", base, REPO_ROOT / "data/annotations")[0]["A6"]
            self.assertEqual(oracle, [[1, 4], [5, 9], [10, 16], [17, 20]])

    def test_consensus_and_modality_inputs(self):
        from scripts.inference.comparisons import consensus
        from scripts.inference.modality import project
        from scripts.common import EMOS

        inputs = [dict(page=1, text="story", image="a", sha256="b", labels={})]
        self.assertEqual(set(project({"pages": inputs}, "text")[0]), {"page", "text"})
        self.assertEqual(set(project({"pages": inputs}, "image")[0]), {"page", "image", "sha256"})
        samples = [dict(pages=[dict(page=1, emotions=dict.fromkeys(EMOS, value))],
                        intent_segments=[dict(start_page=1, end_page=1, intent=intent)])
                   for value, intent in [(0, "逗趣"), (2, "安抚"), (5, "安抚"), (4, "安抚")]]
        three, detail = consensus(samples[:3], 1)
        four, _ = consensus(samples, 1)
        self.assertEqual(three["pages"][0]["emotions"]["快乐"], 2)
        self.assertEqual(four["pages"][0]["emotions"]["快乐"], 3)
        self.assertEqual(detail["selected"], 2)


if __name__ == "__main__":
    unittest.main()
