"""Regression tests for scoring saved stage predictions."""
import json
import tempfile
import unittest
import warnings
from pathlib import Path

from scripts.common import EMOS
from scripts.evaluation.evaluate import evaluate_pair
from scripts.evaluation.postprocess import normalize_one_json, process_file


def segment(start, end, intent="安抚"):
    return dict(start_page=start, end_page=end, intent=intent)


def prediction(segments, scope="full"):
    return dict(
        book_id="book_1",
        meta={"evaluation_scope": scope},
        pages=[dict(page=i, emotions=dict.fromkeys(EMOS, 1)) for i in range(1, 4)],
        intent_segments=segments,
    )


class IntentPredictionTest(unittest.TestCase):
    def test_unassigned_pages_stay_in_denominator(self):
        gold = dict(book_id="book_1", intent_segments=[segment(1, 3)], pages=[
            dict(page=i, labels=dict(primary_emotion="快乐", intent_tag="安抚"))
            for i in range(1, 4)
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "book_1_annotated.json"
            ref.write_text(json.dumps(gold), encoding="utf-8")
            raw = root / "book_1_WHOLE.txt"
            output = root / "book_1_WHOLE_normalized.json"
            for segments, tags in [
                ([segment(1, 2)], ["安抚", "安抚", ""]),
                ([segment(1, 1), segment(3, 3)], ["安抚", "", "安抚"]),
                ([segment(2, 3)], ["", "安抚", "安抚"]),
                ([segment(1, 2), segment(3, 3, "未知")], ["安抚", "安抚", ""]),
                ([], ["", "", ""]),
            ]:
                with self.subTest(segments=segments):
                    raw.write_text(json.dumps(prediction(segments)), encoding="utf-8")
                    with self.assertWarnsRegex(UserWarning, "book_1_WHOLE.txt: no valid intent"):
                        process_file(raw, root, 1)
                    data = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual([p["intent_tag"] for p in data["pages"]], tags)
                    self.assertEqual(data["intent_segments"], segments)
                    metrics = evaluate_pair(ref, output)[0]
                    self.assertEqual(metrics["intent_tag_total"], 3)
                    self.assertEqual(metrics["intent_tag_accuracy"], tags.count("安抚") / 3)

    def test_overlapping_intents_follow_page_order(self):
        raw = prediction([segment(2, 3, "激励"), segment(1, 2)])
        with self.assertWarnsRegex(UserWarning, "conflicting intents on page 2"):
            data = normalize_one_json(raw, 1)
        self.assertEqual([p["intent_tag"] for p in data["pages"]], ["安抚", "激励", "激励"])

    def test_no_warning_for_merged_stages_or_page_only_runs(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data = normalize_one_json(prediction([segment(1, 2), segment(2, 3)]), 1)
            self.assertEqual(data["intent_segments"], [segment(1, 3)])
            normalize_one_json(prediction([], "pages_and_trends"), 1)

    def test_malformed_spans_are_reported(self):
        raw = prediction([segment(2, 1), None, segment(3, 5, "逗趣")], "stages_only")
        with self.assertWarnsRegex(UserWarning, "skipping malformed stage 2"):
            data = normalize_one_json(raw, 1)
        self.assertEqual(data["intent_segments"], [segment(1, 2), segment(3, 3, "逗趣")])
