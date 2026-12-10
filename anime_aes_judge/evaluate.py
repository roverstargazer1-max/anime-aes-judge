"""Evaluate review feedback, human labels, or inference parity without exposing image paths."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import ntpath
from pathlib import Path
import posixpath
import re

import numpy as np
from scipy.stats import rankdata


TIER_CUTS = (4.0, 6.0, 7.0, 8.0)
TIER_NAMES = ("<4", "4–5", "6", "7", "8+")
FEEDBACK_SWEEP = tuple(sorted({*(6 + i / 4 for i in range(9)), 6.30, 7.00, 7.35}))
LABEL_SWEEP = (6.00, 6.30, 6.50, 7.00, 7.35, 7.50, 8.00)
PARITY_CUTS = (6.30, 7.00, 7.35, 8.00)
MARKS = ("ok", "hi", "lo")
SCORE_FIELDS = ("score", "score_fast5", "p_ge4", "p_ge6", "p_ge7", "p_ge8")


class EvaluationError(ValueError):
    """An input or output error with a message safe to show on the console."""


def _read_csv(path: Path, role: str) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            if not fields or "" in fields or len(set(fields)) != len(fields):
                raise EvaluationError(f"{role}: CSV needs a nonempty header with unique column names")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        raise EvaluationError(f"{role}: could not read a valid UTF-8 CSV") from None
    malformed = sum(None in row or None in row.values() for row in rows)
    if malformed:
        raise EvaluationError(f"{role}: {malformed} rows have a different field count than the header")
    return fields, rows


def _key(value: str, match_by: str) -> str:
    value = value.strip()
    if not value:
        return ""
    value = value.replace("\\", "/")
    if match_by == "name":
        return posixpath.basename(value).casefold()
    drive, _ = ntpath.splitdrive(value)
    if drive:
        return ntpath.normpath(value).replace("\\", "/").casefold()
    return posixpath.normpath(value)


def _index(rows: list[dict[str, str]], path_col: str, match_by: str, role: str) -> dict[str, dict[str, str]]:
    result = {}
    missing = duplicates = 0
    for row in rows:
        key = _key(row[path_col], match_by)
        if not key:
            missing += 1
        elif key in result:
            duplicates += 1
        else:
            result[key] = row
    if missing or duplicates:
        raise EvaluationError(f"{role}: {missing} empty and {duplicates} duplicate match keys")
    return result


def _numeric(value: str) -> tuple[float | None, str | None]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "invalid"
    if not math.isfinite(number):
        return None, "nonfinite"
    return number, None


def _rate(hits: int, total: int) -> dict:
    return {"hits": int(hits), "total": int(total), "rate": float(hits / total) if total else None}


def _feedback_stats(rows: list[tuple[float, str, dict[str, str]]], cutoff: float) -> dict:
    marks = Counter(mark for _, mark, _ in rows)
    kept = [mark for score, mark, _ in rows if score >= cutoff]
    rejected = [mark for score, mark, _ in rows if score < cutoff]
    return {
        "cutoff": cutoff,
        "labeled": len(rows),
        "agree": _rate(marks["ok"], len(rows)),
        "high": _rate(marks["hi"], len(rows)),
        "low": _rate(marks["lo"], len(rows)),
        "pass_satisfaction": _rate(sum(mark in ("ok", "lo") for mark in kept), len(kept)),
        "reject_reasonableness": _rate(sum(mark in ("ok", "hi") for mark in rejected), len(rejected)),
    }


def _group_display(value: str, number: int) -> str:
    # Treat values that look like image paths or contain control characters as opaque.
    if re.search(r"[\\/\x00-\x1f\x7f]|\.(?:jpe?g|png|gif|webp|avif|bmp|tiff?|heic|svg)$", value, re.I):
        return f"[group {number}]"
    return (value[:77] + "…" if len(value) > 77 else value) or "(unspecified)"


def feedback(args: argparse.Namespace) -> dict:
    fields, rows = _read_csv(args.csv, "feedback")
    if not {"score", "feedback"}.issubset(fields):
        raise EvaluationError("feedback: CSV needs score and feedback columns")
    valid = []
    unmarked = unknown_marks = invalid_scores = 0
    for row in rows:
        mark = row["feedback"].strip().lower()
        if not mark:
            unmarked += 1
        elif mark not in MARKS:
            unknown_marks += 1
        else:
            score, issue = _numeric(row["score"])
            if issue is None:
                valid.append((score, mark, row))
            else:
                invalid_scores += 1

    breakdown = {}
    groups = ("tier", "source", "stage", "route_reason") + (("top_subdir",) if args.by_subdir else ())
    for field in groups:
        grouped = defaultdict(list)
        for entry in valid:
            grouped[entry[2].get(field, "")].append(entry)
        breakdown[field] = [
            {"group": _group_display(value, i), **_feedback_stats(grouped[value], args.cutoff)}
            for i, value in enumerate(sorted(grouped), 1)
        ]
    return {
        "workflow": "feedback", "rows": len(rows), "unmarked": unmarked, "unknown_marks": unknown_marks,
        "invalid_scores": invalid_scores, "summary": _feedback_stats(valid, args.cutoff), "breakdown": breakdown,
        "threshold_sweep": [_feedback_stats(valid, cutoff) for cutoff in FEEDBACK_SWEEP],
    }


def _average_precision(actual: np.ndarray, pred: np.ndarray) -> float | None:
    positives = int(actual.sum())
    if not positives or positives == len(actual):
        return None
    order = np.argsort(-pred, kind="stable")
    scores, true = pred[order], actual[order]
    endpoints = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    tp = np.cumsum(true)[endpoints]
    return float(np.dot(np.diff(np.r_[0, tp]) / positives, tp / (endpoints + 1)))


def _roc_auc(actual: np.ndarray, pred: np.ndarray) -> float | None:
    positives = int(actual.sum())
    negatives = len(actual) - positives
    if not positives or not negatives:
        return None
    return float((rankdata(pred)[actual].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2:
        return None
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0)) if denominator else None


def _correlations(a: np.ndarray, b: np.ndarray) -> dict:
    return {"pearson": _pearson(a, b), "spearman": _pearson(rankdata(a), rankdata(b))}


def _labels_at_cutoff(actual: np.ndarray, pred: np.ndarray, cutoff: float) -> dict:
    kept = pred >= cutoff
    positives = actual >= 7.0
    tp = int((kept & positives).sum())
    keep_n, pos_n = int(kept.sum()), int(positives.sum())
    gem = actual >= 8.0
    return {
        "cutoff": cutoff,
        "kept": _rate(keep_n, len(actual)),
        "precision_at_7": _rate(tp, keep_n),
        "recall_at_7": _rate(tp, pos_n),
        "f1_at_7": 2 * tp / (keep_n + pos_n) if keep_n + pos_n else None,
        "clean_purity": _rate((kept & (actual >= 6.0)).sum(), keep_n),
        "false_high_lt5": _rate((kept & (actual < 5.0)).sum(), keep_n),
        "false_high_le3": _rate((kept & (actual <= 3.0)).sum(), keep_n),
        "buried_gems": _rate((~kept & gem).sum(), gem.sum()),
    }


def labels(args: argparse.Namespace) -> dict:
    score_fields, score_rows = _read_csv(args.scores, "scores")
    label_fields, label_rows = _read_csv(args.labels, "labels")
    if not {args.path_col, args.score_col}.issubset(score_fields):
        raise EvaluationError("scores: missing the configured path or score column")
    if not {args.path_col, args.label_col}.issubset(label_fields):
        raise EvaluationError("labels: missing the configured path or label column")
    scores = _index(score_rows, args.path_col, args.match_by, "scores")
    truth = _index(label_rows, args.path_col, args.match_by, "labels")
    keys = sorted(scores.keys() & truth.keys())
    known, predicted = [], []
    invalid_pairs = 0
    for key in keys:
        a, issue_a = _numeric(truth[key][args.label_col])
        p, issue_p = _numeric(scores[key][args.score_col])
        if issue_a or issue_p or not 1.0 <= a <= 10.0 or not 1.0 <= p <= 10.0:
            invalid_pairs += 1
            continue
        known.append(a)
        predicted.append(p)
    if not known:
        raise EvaluationError(f"labels: no valid matched rows ({len(keys)} matched, {invalid_pairs} invalid)")

    a, p = np.array(known), np.array(predicted)
    ta, tp = (np.searchsorted(TIER_CUTS, x, side="right") for x in (a, p))
    confusion = np.zeros((5, 5), dtype=np.int64)
    np.add.at(confusion, (ta, tp), 1)
    weight = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) / len(a)
    weighted_expected = (weight * expected).sum()
    qwk = float(1 - (weight * confusion).sum() / weighted_expected) if weighted_expected and len(np.unique(ta)) > 1 else None
    return {
        "workflow": "labels", "n": len(a), "matched": len(keys), "invalid_pairs": invalid_pairs,
        "scores_without_labels": len(scores) - len(keys), "labels_without_scores": len(truth) - len(keys),
        "auc_at_7": _roc_auc(a >= 7, p), "pr_auc_at_7": _average_precision(a >= 7, p), "qwk5": qwk,
        **_correlations(a, p), "mae": float(np.abs(a - p).mean()), "rmse": float(np.sqrt(np.square(a - p).mean())),
        "operating_point": _labels_at_cutoff(a, p, args.cutoff),
        "tiers": TIER_NAMES, "confusion_matrix": confusion.tolist(),
        "threshold_sweep": [_labels_at_cutoff(a, p, cutoff) for cutoff in LABEL_SWEEP],
    }


def _deltas(delta: np.ndarray) -> dict:
    return {
        "n": len(delta),
        "mean_abs": float(delta.mean()) if len(delta) else None,
        "p99_abs": float(np.percentile(delta, 99)) if len(delta) else None,
        "max_abs": float(delta.max()) if len(delta) else None,
    }


def parity(args: argparse.Namespace) -> dict:
    required = {"path", "score", "stage", "route_reason"}
    base_fields, base_rows = _read_csv(args.baseline, "baseline")
    cand_fields, cand_rows = _read_csv(args.candidate, "candidate")
    base_set, cand_set = set(base_fields), set(cand_fields)
    schema = {
        "same_columns": base_set == cand_set,
        "baseline_missing_required": len(required - base_set),
        "candidate_missing_required": len(required - cand_set),
        "baseline_only_columns": len(base_set - cand_set),
        "candidate_only_columns": len(cand_set - base_set),
    }
    schema["passed"] = schema["same_columns"] and not (schema["baseline_missing_required"] or schema["candidate_missing_required"])

    quality = {}
    for side, fields, rows in (("baseline", base_set, base_rows), ("candidate", cand_set, cand_rows)):
        issue_counts = Counter()
        for row in rows:
            for field in SCORE_FIELDS:
                if field not in fields or (field == "score_fast5" and not row[field].strip()):
                    continue
                _, issue = _numeric(row[field])
                if issue:
                    issue_counts[issue] += 1
        quality[side] = {"rows": len(rows), "nan_or_inf": issue_counts["nonfinite"], "invalid_numeric": issue_counts["invalid"]}

    same_stage, fast, full = [], [], []
    base_values, cand_values = [], []
    stage_flips = reason_flips = route_flips = 0
    matched = baseline_only = candidate_only = None
    if required.issubset(base_set) and required.issubset(cand_set):
        baseline = _index(base_rows, "path", "path", "baseline")
        candidate = _index(cand_rows, "path", "path", "candidate")
        keys = sorted(baseline.keys() & candidate.keys())
        matched, baseline_only, candidate_only = len(keys), len(baseline) - len(keys), len(candidate) - len(keys)
        for key in keys:
            base, cand = baseline[key], candidate[key]
            same = base["stage"] == cand["stage"]
            same_reason = base["route_reason"] == cand["route_reason"]
            stage_flips += not same
            reason_flips += not same_reason
            route_flips += not (same and same_reason)
            a, issue_a = _numeric(base["score"])
            b, issue_b = _numeric(cand["score"])
            if issue_a or issue_b:
                continue
            base_values.append(a)
            cand_values.append(b)
            same_stage.append(same)
            fast.append(same and base["stage"] == "fast5")
            full.append(same and base["stage"] == "full6")

    a, b = np.array(base_values), np.array(cand_values)
    delta = np.abs(a - b)
    overall = _deltas(delta)
    limits = {"mean_abs": args.max_mean_abs, "p99_abs": args.max_p99_abs, "max_abs": args.max_abs}
    tolerances_passed = len(delta) > 0 and all(overall[k] <= limit for k, limit in limits.items())
    passed = (
        schema["passed"] and matched > 0 and baseline_only == candidate_only == 0 and tolerances_passed
        and not any(q["nan_or_inf"] or q["invalid_numeric"] for q in quality.values())
    )
    return {
        "workflow": "parity", "passed": passed, "schema": schema, "quality": quality,
        "matched": matched, "baseline_only": baseline_only, "candidate_only": candidate_only,
        "score_delta": {"all": overall, **{
            key: _deltas(delta[np.array(mask, dtype=bool)])
            for key, mask in (("same_stage", same_stage), ("fast5", fast), ("full6", full))
        }},
        "limits": limits, "tolerances_passed": tolerances_passed, **_correlations(a, b),
        "stage_flips": stage_flips, "route_reason_flips": reason_flips, "route_flips": route_flips,
        "threshold_flips": {f"{t:.2f}": int(np.count_nonzero((a >= t) != (b >= t))) for t in PARITY_CUTS},
    }


def _cell(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, dict):
        rate = value["rate"]
        return f"{value['hits']}/{value['total']} ({rate:.2%})" if rate is not None else "0/0 (n/a)"
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _table(headers, rows) -> None:
    matrix = [list(headers), *[[_cell(item) for item in row] for row in rows]]
    widths = [max(map(len, col)) for col in zip(*matrix)]
    for i, row in enumerate(matrix):
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
        if i == 0:
            print("  ".join("-" * width for width in widths))


def _fb_rows(items, first_key: str):
    for item in items:
        first = f"{item[first_key]:.2f}" if first_key == "cutoff" else item[first_key]
        yield first, *(item[key] for key in ("labeled", "agree", "high", "low", "pass_satisfaction", "reject_reasonableness"))


def _print_feedback(report: dict) -> None:
    summary = report["summary"]
    print(f"Feedback: {summary['labeled']} labeled / {report['rows']} rows; {report['unmarked']} unmarked, "
          f"{report['unknown_marks']} unknown marks, {report['invalid_scores']} invalid scores")
    cols = ("Labeled", "Agree", "Too high", "Too low", "Pass satisfied", "Reject reasonable")
    _table(("Cutoff", *cols), _fb_rows([summary], "cutoff"))
    for key, groups in report["breakdown"].items():
        if groups:
            print(f"\nBy {key}")
            _table(("Group", *cols), _fb_rows(groups, "group"))
    print("\nThreshold sweep")
    _table(("Cutoff", *cols), _fb_rows(report["threshold_sweep"], "cutoff"))


def _print_labels(report: dict) -> None:
    print(f"Labels: {report['n']} valid pairs / {report['matched']} matched; {report['invalid_pairs']} invalid, "
          f"{report['scores_without_labels']} scores and {report['labels_without_scores']} labels unmatched")
    keys = ("auc_at_7", "pr_auc_at_7", "qwk5", "pearson", "spearman", "mae", "rmse")
    _table(("AUC@7", "PR-AUC@7 (AP)", "QWK5", "Pearson", "Spearman", "MAE", "RMSE"),
           [[report[k] for k in keys]])
    op = report["operating_point"]
    print(f"\nOperating point at prediction cutoff {op['cutoff']:.2f} (human positive ≥7)")
    _table(("Precision@7", "Recall@7", "F1@7"), [[op[k] for k in ("precision_at_7", "recall_at_7", "f1_at_7")]])
    print("\nConfusion matrix")
    _table(("True / Pred", *report["tiers"]), zip(report["tiers"], *np.array(report["confusion_matrix"]).T))
    print("\nRetention and threshold sweep")
    _table(("Cutoff", "Kept", "Label ≥6 in kept", "Label <5 in kept", "Label ≤3 in kept", "Label ≥8 dropped"),
           ((f"{x['cutoff']:.2f}", *(x[k] for k in ("kept", "clean_purity", "false_high_lt5", "false_high_le3", "buried_gems")))
            for x in (op, *(x for x in report["threshold_sweep"] if x["cutoff"] != op["cutoff"]))))


def _print_parity(report: dict) -> None:
    schema = report["schema"]
    print(f"Parity: {'PASS' if report['passed'] else 'FAIL'} | schema: {'PASS' if schema['passed'] else 'FAIL'} | "
          f"matched: {_cell(report['matched'])} | baseline only: {_cell(report['baseline_only'])} | "
          f"candidate only: {_cell(report['candidate_only'])}")
    if not schema["passed"]:
        _table(("Schema check", "Result"), ((k, v) for k, v in schema.items() if k != "passed"))
    _table(("Input", "Rows", "NaN/Inf values", "Invalid numeric values"),
           ((key, q["rows"], q["nan_or_inf"], q["invalid_numeric"]) for key, q in report["quality"].items()))
    print()
    stats = ("mean_abs", "p99_abs", "max_abs")
    _table(("Score group", "N", "Mean |Δ|", "P99 |Δ|", "Max |Δ|"),
           [*((k, d["n"], *(d[s] for s in stats)) for k, d in report["score_delta"].items()),
            ("Limit (all)", "—", *(report["limits"][s] for s in stats))])
    print(f"\nPearson: {_cell(report['pearson'])} | Spearman: {_cell(report['spearman'])} | "
          f"route flips: {report['route_flips']} (stage: {report['stage_flips']}, reason: {report['route_reason_flips']})")
    _table(("Cutoff", "Flips"), report["threshold_flips"].items())


def _cutoff(value: str) -> float:
    number, issue = _numeric(value)
    if issue or not 1 <= number <= 10:
        raise argparse.ArgumentTypeError("expected a finite cutoff between 1 and 10")
    return number


def _limit(value: str) -> float:
    number, issue = _numeric(value)
    if issue or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative tolerance")
    return number


def configure_parser(parser: argparse.ArgumentParser) -> None:
    modes = parser.add_subparsers(dest="workflow", required=True)
    human = modes.add_parser("feedback", help="Summarize exported gallery review marks")
    human.add_argument("--csv", type=Path, required=True)
    human.add_argument("--cutoff", type=_cutoff, default=7.0)
    human.add_argument("--by-subdir", action="store_true")
    labeled = modes.add_parser("labels", help="Compare model scores against human ratings")
    labeled.add_argument("--scores", type=Path, required=True)
    labeled.add_argument("--labels", type=Path, required=True)
    labeled.add_argument("--score-col", default="score")
    labeled.add_argument("--label-col", default="score")
    labeled.add_argument("--path-col", default="path")
    labeled.add_argument("--match-by", choices=("path", "name"), default="path",
                         help="Use normalized paths or case-insensitive basenames; duplicates are rejected")
    labeled.add_argument("--cutoff", type=_cutoff, default=7.0)
    compare = modes.add_parser("parity", help="Check score regression tolerances on the same inputs")
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--max-mean-abs", type=_limit, default=0.004)
    compare.add_argument("--max-p99-abs", type=_limit, default=0.020)
    compare.add_argument("--max-abs", type=_limit, default=0.035)
    for subparser in (human, labeled, compare):
        subparser.add_argument("--json-out", type=Path, help="Write the same aggregate report as JSON")


def run(args: argparse.Namespace) -> int:
    import sys

    workflow, display = {
        "feedback": (feedback, _print_feedback), "labels": (labels, _print_labels), "parity": (parity, _print_parity),
    }[args.workflow]
    try:
        report = workflow(args)
        display(report)
        if args.json_out is not None:
            try:
                args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            except OSError:
                raise EvaluationError("could not write JSON report") from None
    except EvaluationError as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return 2
    return 0 if report.get("passed", True) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anime-aes-judge evaluate", description=__doc__)
    configure_parser(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
