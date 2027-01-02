"""Prepare development images and seven-intensity supervision for Qwen LoRA."""
import ast
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scripts.common import DATA, DEV, EMOS, ROOT, batch, check, read, save, write


def problem(gold):
    pages = gold["pages"]
    nodes, fixed, trends = [], [], []
    for idx, p in enumerate(pages, 1):
        a = p["labels"]
        check(p["page"] == idx, "page order")
        primary = a["primary_emotion"]
        nodes.append((idx, primary))
        for e in a["secondary_emotions"]:
            nodes.append((idx, e))
            fixed.append(((idx, e), (idx, primary), 1))
        for mark in a["prev_trend_marks"]:
            e, s = mark[:-1], mark[-1]
            prev, cur = (idx - 1, e), (idx, e)
            check(prev in nodes and cur in nodes, "trend missing adjacent emotion")
            if e not in (
                primary,
                pages[idx - 2]["labels"]["primary_emotion"],
            ):
                continue
            trends.append((idx, e, s))
    check(len(nodes) == len(set(nodes)), "duplicate emotion")
    return nodes, fixed, trends


def edges(mark):
    i, e, s = mark
    a, b = (i - 1, e), (i, e)
    return (
        [(a, b, 1)] if s == "+" else [(b, a, 1)] if s == "-" else [(a, b, 0), (b, a, 0)]
    )


def reconstruct(g):
    nodes, fixed, marks = problem(g)
    nodes.sort(key=lambda v: (v[0], EMOS.index(v[1])))
    index = {v: i for i, v in enumerate(nodes)}
    base = [
        4 if e == g["pages"][i - 1]["labels"]["primary_emotion"] else 2
        for i, e in nodes
    ]
    n, m = len(nodes), len(marks)
    # Variables: present intensities, relaxed trend indicators, absolute deviations.
    size = 2 * n + m
    lo = np.r_[np.ones(n), np.zeros(m + n)]
    hi = np.r_[5 * np.ones(n), np.ones(m), 4 * np.ones(n)]
    constraints = []

    def row(items, lower, upper=np.inf):
        c = np.zeros(size)
        for i, w in items:
            c[i] = w
        constraints.append(LinearConstraint(c, lower, upper))

    for a, b, d in fixed:
        row([(index[b], 1), (index[a], -1)], d)
    for j, mark in enumerate(marks):
        for a, b, d in edges(mark):
            row([(index[b], 1), (index[a], -1), (n + j, 5)], d)
    for i, b in enumerate(base):
        row([(n + m + i, 1), (i, 1)], b)
        row([(n + m + i, 1), (i, -1)], -b)

    def minimize(items):
        c = np.zeros(size)
        for i, w in items:
            c[i] = w
        r = milp(
            c,
            integrality=np.ones(size),
            bounds=Bounds(lo, hi),
            constraints=constraints,
            options={"mip_rel_gap": 0, "presolve": False},
        )
        check(r.success, r.message)
        x = np.rint(r.x).astype(int)
        check(abs(r.fun - c @ x) < 1e-5, "nonintegral optimum")
        return x, int(c @ x)

    best = []
    for objective in [
        [(n + j, 1) for j, v in enumerate(marks) if v[-1] != "="],
        [(n + j, 1) for j, v in enumerate(marks) if v[-1] == "="],
        [(n + m + i, 1) for i in range(n)],
    ]:
        _, v = minimize(objective)
        row(objective, v, v)
        best.append(v)
    # Lexicographically smallest remaining solution. Base 5 blocks are exact
    # for digits 1..5, without using huge floating-point coefficients.
    for i in range(0, n, 6):
        end = min(i + 6, n)
        x, _ = minimize([(j, 5 ** (end - 1 - j)) for j in range(i, end)])
        lo[i:end] = hi[i:end] = x[i:end]
    values = {node: int(x[k]) for k, node in enumerate(nodes)}
    lost = [v for v in marks if any(values[b] < values[a] + d for a, b, d in edges(v))]
    check(
        best
        == [
            sum(v[-1] != "=" for v in lost),
            sum(v[-1] == "=" for v in lost),
            sum(abs(values[k] - b) for k, b in zip(nodes, base)),
        ],
        "priority check",
    )
    check(all(values[b] >= values[a] + d for a, b, d in fixed), "primary ranking")
    return dict(
        pages=[
            dict(page=i, emotions={e: values.get((i, e), 0) for e in EMOS})
            for i in range(1, len(g["pages"]) + 1)
        ],
        intent_segments=g["intent_segments"],
    )


def main():
    dev = batch(DEV / "books", DEV / "annotations", True)
    prompts = {}
    for node in ast.parse((ROOT / "scripts/inference/run_baselines.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in (
            "PROMPT_HEAD",
            "PROMPT_TAIL",
            "DEFAULT_INSTRUCTIONS",
        ):
            prompts[node.targets[0].id] = ast.literal_eval(node.value)
    check(len(prompts) == 3, "missing prompts")
    save(DATA / "prompts.json", prompts)

    training = []
    for b in dev:
        g = read(DEV / "annotations" / (b["book_id"] + "_annotated.json"))
        training.append(dict(b, target=reconstruct(g)))
    write("qwen_intensity34", training)


if __name__ == "__main__":
    main()
