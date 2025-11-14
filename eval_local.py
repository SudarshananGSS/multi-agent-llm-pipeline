#!/usr/bin/env python3
import argparse, json, math, sys, csv
from collections import defaultdict, OrderedDict
from typing import Dict, List, Tuple, Any

EPS = 1e-6  # epsilon smoothing for distributions
BETA = 0.3  # S_0.3 beta

def js_divergence(p: List[float], q: List[float]) -> float:
    """Jensen–Shannon divergence with base-2 logs."""
    m = [(pi + qi) * 0.5 for pi, qi in zip(p, q)]
    def kl(a, b):
        s = 0.0
        for ai, bi in zip(a, b):
            if ai > 0.0:
                s += ai * (math.log(ai/bi, 2))
        return s
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def smooth_and_norm(dist: Dict[str, float], option_order: List[str]) -> List[float]:
    vec = []
    for opt in option_order:
        vec.append(max(EPS, float(dist.get(opt, 0.0))))
    s = sum(vec)
    if s <= 0.0:
        # fallback uniform if everything was zero/invalid
        return [1.0/len(vec)] * len(vec)
    return [v/s for v in vec]

def s_beta_harmonic(p: List[float], q: List[float], beta: float = BETA) -> float:
    """S_beta score with beta=0.3; uses capped informativeness as specified."""
    # A = 1 - JS_div(P, Q)
    js_pq = js_divergence(p, q)
    A = 1.0 - js_pq

    # B' = min(JS_div(Q,U), JS_div(P,U)) where U is uniform
    n = len(p)
    U = [1.0 / n] * n
    js_qu = js_divergence(q, U)
    js_pu = js_divergence(p, U)
    B_cap = min(js_qu, js_pu)

    # S = ((1 + beta^2) * A * B') / (beta^2 * A + B')
    numerator = (1.0 + beta**2) * A * B_cap
    denom = (beta**2) * A + B_cap
    return 0.0 if denom == 0.0 else numerator / denom

def average_precision_at_k(pred: list, gold_set: set, k: int = 100, normalize_ids: bool = False) -> float:
    """
    AP@K with:
      - order-preserving dedup of predictions
      - optional ID normalization (strip/lower)
      - denominator = min(K, |gold|) so perfect @K can achieve 1.0
    """
    if not gold_set:
        return 0.0

    # Optional normalization for robustness
    if normalize_ids:
        norm = lambda x: x.strip().lower()
        gold_set = {norm(x) for x in gold_set}
        seen = set()
        dedup_pred = []
        for p in pred:
            p2 = norm(str(p))
            if p2 not in seen:
                seen.add(p2)
                dedup_pred.append(p2)
        pred = dedup_pred
    else:
        # Order-preserving dedup without normalization
        seen = set()
        dedup_pred = []
        for p in pred:
            if p not in seen:
                seen.add(p)
                dedup_pred.append(p)
        pred = dedup_pred

    # Truncate after dedup
    pred = pred[:k]

    # Compute AP@K
    hits = 0
    precisions_sum = 0.0
    for i, pid in enumerate(pred, start=1):
        if pid in gold_set:
            hits += 1
            precisions_sum += hits / i

    denom = min(k, len(gold_set))
    return 0.0 if denom == 0 else precisions_sum / denom


def parse_ground(path: str) -> Tuple[OrderedDict, Dict[str, List[str]]]:
    """
    Returns:
      gold_dists: OrderedDict[str -> Dict[option -> prob]]
      gold_supports: Dict[str -> List[support_id]]
    The question key is the string key in the JSON top-level object.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=OrderedDict)
    gold_dists = OrderedDict()
    gold_supports = {}
    for q, obj in data.items():
        if "distribution" not in obj:
            raise ValueError(f"Ground truth for '{q}' missing 'distribution'")
        gold_dists[q] = obj["distribution"]
        gold_supports[q] = list(obj.get("supports", []))
    return gold_dists, gold_supports

def parse_submission(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Flexible parser. For each row, returns:
      {
        'distribution': Dict[option -> prob],
        'supports': List[str]
      }
    Accepts either:
      - a 'distribution' JSON column, and 'supports' JSON/str column, or
      - per-option probability columns that match ground-truth option names exactly,
        plus a 'supports' column.
    Also accepts supports as comma/space separated list if not JSON.
    """
    rows = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = [h.strip() for h in reader.fieldnames or []]
        if "question" in headers:
            qkey = "question"
        elif "Question" in headers:
            qkey = "Question"
        else:
            raise ValueError("submission.csv must contain a 'question' (or 'Question') column")

        for raw in reader:
            q = (raw.get("question") or raw.get("Question") or "").strip()
            if not q:
                continue

            # Try distribution field first
            dist = {}
            supports_list = []

            # distribution as JSON
            if "distribution" in raw and raw["distribution"]:
                try:
                    dist = json.loads(raw["distribution"])
                except Exception:
                    # maybe it's a pipe/comma separated pair list? give up cleanly
                    pass

            # supports: JSON or delimited string
            sup_raw = raw.get("supports") or raw.get("Supports") or ""
            if sup_raw:
                s = sup_raw.strip()
                if s.startswith("["):
                    try:
                        supports_list = json.loads(s)
                    except Exception:
                        supports_list = []
                else:
                    # split on commas and/or spaces
                    parts = [p.strip() for chunk in s.split(",") for p in chunk.strip().split()]
                    supports_list = [p for p in parts if p]

            # If distribution not found, try per-option columns later when we have gt option names
            rows[q] = {
                "raw": raw,
                "dist": dist,
                "supports": supports_list
            }
    return rows

def normalize_option_names(names: List[str]) -> List[str]:
    # Keep exact names to match ground truth; just strip whitespace
    return [n.strip() for n in names]

def extract_dist_from_columns(raw_row: Dict[str, str], opt_names: List[str]) -> Dict[str, float]:
    out = {}
    for opt in opt_names:
        if opt in raw_row and raw_row[opt] != "":
            try:
                out[opt] = float(raw_row[opt])
            except Exception:
                out[opt] = 0.0
        else:
            # also try a sanitized header variant
            candidates = [opt, opt.lower(), opt.replace(" ", "_"), opt.replace(" ", "")]
            found = None
            for c in candidates:
                if c in raw_row and raw_row[c] != "":
                    found = c
                    break
            if found is not None:
                try:
                    out[opt] = float(raw_row[found])
                except Exception:
                    out[opt] = 0.0
            else:
                out[opt] = 0.0
    return out

def main():
    ap = argparse.ArgumentParser(description="Local evaluator for MAS dev: S_0.3 and MAP@100")
    ap.add_argument("--submission", required=True, help="Path to submission.csv")
    ap.add_argument("--ground", required=True, help="Path to dev_groundtruth.json")
    ap.add_argument("--out", default=None, help="Optional path to write detailed metrics JSON")
    args = ap.parse_args()

    # Load ground truth
    gold_dists, gold_supports = parse_ground(args.ground)

    # Load submission (flex parser)
    sub_rows = parse_submission(args.submission)

    # Iterate questions in ground truth order for stable reporting
    per_q = []
    missing_in_submission = []
    extra_in_submission = set(sub_rows.keys()) - set(gold_dists.keys())

    for q, gt_dist in gold_dists.items():
        gt_opts = list(normalize_option_names(list(gt_dist.keys())))
        gt_vec = smooth_and_norm(gt_dist, gt_opts)
        gt_support_set = set(gold_supports.get(q, []))

        if q not in sub_rows:
            missing_in_submission.append(q)
            per_q.append({
                "question": q,
                "S_0.3": 0.0,
                "JS_div": 1.0,         # worst
                "A_one_minus_JS": 0.0,
                "B_cap": 0.0,
                "MAP@100": 0.0,
                "notes": "question missing in submission"
            })
            continue

        row = sub_rows[q]
        # Determine predicted distribution
        if row["dist"]:
            pred_dist = {k.strip(): float(v) for k, v in row["dist"].items()}
            # align to gt option names only, ignore any extra keys
            pred_dist = {opt: pred_dist.get(opt, 0.0) for opt in gt_opts}
        else:
            # build from per-option columns
            pred_dist = extract_dist_from_columns(row["raw"], gt_opts)

        # Normalize pred
        q_vec = smooth_and_norm(pred_dist, gt_opts)

        # Compute S_0.3 components
        js_pq = js_divergence(gt_vec, q_vec)
        A = 1.0 - js_pq
        n = len(gt_vec)
        U = [1.0 / n] * n
        js_qu = js_divergence(q_vec, U)
        js_pu = js_divergence(gt_vec, U)
        B_cap = min(js_qu, js_pu)
        s03 = s_beta_harmonic(gt_vec, q_vec, beta=BETA)

        # Supports parsing (already list if present)
        supports = row["supports"]
        # if not provided, accept alternate column name like 'support_ids'
        if not supports:
            alt = row["raw"].get("support_ids") or row["raw"].get("Support_IDs") or ""
            if alt:
                parts = [p.strip() for chunk in alt.split(",") for p in chunk.strip().split()]
                supports = [p for p in parts if p]

        map100 = average_precision_at_k(supports, gt_support_set, k=100)

        per_q.append({
            "question": q,
            "S_0.3": s03,
            "JS_div": js_pq,
            "A_one_minus_JS": A,
            "B_cap": B_cap,
            "MAP@100": map100,
            "num_pred_supports": len(supports),
            "num_gold_supports": len(gt_support_set),
        })

    # Aggregates
    def mean(xs): return sum(xs) / len(xs) if xs else 0.0
    agg = {
        "num_questions": len(per_q),
        "mean_S_0.3": mean([r["S_0.3"] for r in per_q]),
        "mean_JS_div": mean([r["JS_div"] for r in per_q]),
        "mean_MAP@100": mean([r["MAP@100"] for r in per_q]),
        "missing_questions": missing_in_submission,
        "extra_questions_in_submission": sorted(list(extra_in_submission)),
    }

    # Pretty print summary
    print("=== Local Evaluation (dev) ===")
    print(f"Questions:            {agg['num_questions']}")
    print(f"Mean S_0.3:           {agg['mean_S_0.3']:.6f}")
    print(f"Mean JS_div (lower=better): {agg['mean_JS_div']:.6f}")
    print(f"Mean MAP@100:         {agg['mean_MAP@100']:.6f}")
    if missing_in_submission:
        print(f"WARNING: {len(missing_in_submission)} questions missing from submission.")
    if extra_in_submission:
        print(f"NOTE: {len(extra_in_submission)} extra questions present in submission (ignored).")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"aggregate": agg, "per_question": per_q}, f, indent=2, ensure_ascii=False)
        print(f"\nWrote detailed report to: {args.out}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(1)
