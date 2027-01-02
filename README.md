# Emo-FOLIO and MOSAIC · Emotion Dynamics and Narrative Organization in Picture Books

How do readers’ emotions change as a picture book unfolds? **Emo-FOLIO** is a multimodal benchmark for studying how these changes relate to narrative stages and their communicative intents. **MOSAIC** uses the predicted story structure to estimate emotion intensities on each page.

## Data and annotations

Each book pairs illustrations with page texts in reading order and provides four types of annotation.

### Page-level emotions · 7 categories

Each page has one **primary emotion** and may have additional secondary emotions.

**Joy, sadness, fear, anger, surprise, calmness, curiosity**

### Cross-page emotion trends · 3 categories

A trend is recorded on the later of two adjacent pages when an emotion appears on both and is primary on at least one.

**Increase (`+`), decrease (`-`), no change (`=`)**

### Narrative stages

Key events, turning points and shifts in intent guide segmentation. Each stage has a start and end page. Stages cover the story without gaps or overlaps.

### Communicative intents · 8 categories

Each stage has one communicative intent shared by all its pages.

**Soothing, encouraging, amusing, arousing curiosity, creating tension, expressing sympathy, conveying information, educational inspiration**

### Public materials

The [catalog](data/catalog.csv) lists all books. Page-level materials are available for the development set only. They include [illustrations](data/images/), page texts in [Chinese](data/books/) and [English](data/books_en/), and corresponding [Chinese](data/annotations/) and [English](data/annotations_en/) annotations. A [manual annotation tool](tools/annotation/) is also available.

## MOSAIC

[MOSAIC](scripts/inference/run_mosaic.py) is a structured inference framework. The same multimodal model processes a complete book in three steps.

1. **[Narrative scaffold](mosaic/step_a.py)** — Summarize the story and identify textual cues, visual cues and candidate emotions for each page.
2. **[Stage segmentation and intent](mosaic/step_b.py)** — Combine the scaffold with the page texts to predict stage boundaries and communicative intents.
3. **[Local emotion estimation](mosaic/step_c.py)** — Use the predicted stages to form windows and score each emotion from 0 to 5 per page. Text and scores from the end of the preceding window provide continuity.

## Experiments and evaluation

### Comparisons and ablations

The comparison methods include [Full-book End-to-End (E2E) and Chain-of-Thought](scripts/inference/run_baselines.py), [Summarize-then-Answer, Self-Consistency and Hierarchical Window](scripts/inference/comparisons.py), [EmObserver](scripts/inference/emobserver.py) and [E2E + LoRA training](scripts/finetuning/).

[Framework ablations](scripts/inference/run_ablation.sh) vary the windowing strategy, evidence cues and continuity anchor. [Text-only and image-only runs](scripts/inference/modality.py) use [multimodal MOSAIC](scripts/inference/run_mosaic.py) as the reference.

### Evaluation

[Post-processing](scripts/evaluation/postprocess.py) derives emotion labels and trends from predicted intensities and merges adjacent stages with the same intent. The [evaluation script](scripts/evaluation/evaluate.py) scores each book and averages each metric over books with a valid score.

- **Page** — Primary Accuracy requires the annotated primary emotion to have the highest positive score. Ties count. Multilabel Precision, Recall and F1 assess the full set of emotions.
- **Transition** — Gold-Anchored Trend Accuracy evaluates direction only for annotated increases and decreases.
- **Stage** — Boundary F1 measures boundary detection. Intent Accuracy scores page-level intent. Intent-Aware Segment F1 matches stages one-to-one with the same intent and a span intersection over union of at least 0.3.

When scoring saved predictions, post-processing warns about missing or unrecognized intents. Pages without a valid prediction keep an empty intent tag and count as incorrect in Intent Accuracy. No stages are added to fill gaps. If stages with different valid intents overlap, the later stage in page order supplies the page tag. Input checks for page records, emotion scores and live inference remain in place.

### Running the example

Install the [core dependencies](requirements.txt), then post-process and evaluate [E2E and MOSAIC predictions for one book](examples/book_1/gpt-4o/) offline using its Chinese annotations.

```bash
USE_PRECOMPUTED=1 MODE=all bash scripts/run_pipeline.sh
```

For live inference, see the [pipeline](scripts/run_pipeline.sh) and [model configuration template](configs/example.env).

---

If you use the data or code, please cite [*Towards Multi-Image Narrative Understanding: Connecting Emotion Dynamics and Narrative Organization*](CITATION.cff). The [MIT license](LICENSE) covers code only. See the [data notice](DATA_NOTICE.md) for data rights and usage restrictions.
