"""Re-score the stored placements and derive the report's case-study evidence.

Run from the repository root with python -m src.report_analysis. All times in
the output are estimated inference latency in milliseconds under the course
model. Differences use the direction specified in the output field name.
"""

import argparse
import csv
import json
from math import isclose
from pathlib import Path


def index_cases(records):
    """Index the required two blocks and fifteen levels, rejecting missing or duplicate cases."""
    cases = {}
    for row in records:
        key = row["block"], int(row["l_init"])
        if key in cases:
            raise ValueError(f"Duplicate stored case: {key}")
        cases[key] = row
    expected = {(block, level) for block in ("MLP", "Attention") for level in range(15)}
    if cases.keys() != expected:
        raise ValueError(f"Unexpected or missing stored cases: {cases.keys() ^ expected}")
    return cases


def check_close(actual, expected, context):
    """Require agreement to the six decimal places used in the archived CSV."""
    if not isclose(actual, float(expected), rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{context}: re-scored {actual}, expected {expected}")


def score_costs(model, score):
    """Separate original operator latency from the cost of charged bootstrap units."""
    original = sum(model.latency[op](score.l_in[name]) for name, op, _, _ in model.nodes)
    # The two course bootstrap prices are level-independent; B2 bills pairs.
    bootstrap = (score.n_b1 * model.latency["Bootstrap1"](0)
                 + score.n_b2 * model.latency["Bootstrap2"](0))
    check_close(original + bootstrap, score.latency, "Cost decomposition")
    return {"b1_ciphertexts": score.n_b1, "b2_pairs": score.n_b2,
            "depth": score.depth, "budget": score.budget, "utilization": round(score.utilization, 8),
            "bootstrap_ms": round(bootstrap, 6), "original_operator_ms": round(original, 6),
            "total_ms": round(score.latency, 6)}


def operator_changes(model, before, after):
    """Price each original operator at its two observed inputs, retaining nonzero changes."""
    changed = []
    for name, op, _, _ in model.nodes:
        first, last = before.l_in[name], after.l_in[name]
        change = model.latency[op](last) - model.latency[op](first)
        if abs(change) > 1e-9:
            changed.append({"node": name, "op": op, "input_before": first, "input_after": last,
                            "after_minus_before_ms": round(change, 6)})
    return changed


def diagram_state(model, score):
    """Archive measured physical edges and inserted nodes for figures on machines without the scorer."""
    return {
        "insertions": [{"node": name, "operator": op, "level_in": score.l_in[name],
                        "level_out": score.l_out[name]}
                       for name, op, _, _ in score.nodes if name not in model.node_by_name],
        "edges": [{"source": u, "target": v, "ciphertexts": count, "level": score.edge_lvl[u, v]}
                  for u, v, count in score.edges],
    }


def mlp_evidence(model, placements, scores, baselines):
    """Trace each physical edge at levels 6 and 14 and test transferring the latter to 13."""
    from src.placement import InvalidPlacement

    examples = {}
    for level in (6, 14):
        score = scores["MLP", level]
        examples[str(level)] = {
            "official": score_costs(model, baselines["MLP", level]),
            "found": score_costs(model, score),
            **diagram_state(model, score),
        }
    placement = placements["MLP", 14]
    try:
        model.compile(placement, 13)
    except InvalidPlacement as error:
        trial = {"feasible": False, "legality_check": str(error)}
    else:
        trial = {"feasible": True, "total_ms": round(model.evaluate(placement, 13).latency, 6)}
    # These five operators form the sequential MLP segment before the residual join.
    segment = ["Mul_mask_mlp", "PCMM3_mlp", "Mul_affine_mlp", "GELU_mlp", "PCMM4_mlp"]
    costs = {name: model.node_by_name[name][2] for name in segment}
    return {"placements_by_level": examples, "level14_placement_at_13": trial,
            "original_operators": {node: op for node, op, _, _ in model.nodes},
            "front_segment_level_costs": costs, "front_segment_total_level_cost": sum(costs.values())}


def attention_evidence(model, placements, scores, baselines):
    """Explain baseline savings and the cost of transferring the level-7 placement to level 8."""
    examples = {}
    for level in (6, 7, 8):
        official = score_costs(model, baselines["Attention", level])
        found = score_costs(model, scores["Attention", level])
        savings = {key: round(official[key] - found[key], 6)
                   for key in ("bootstrap_ms", "original_operator_ms", "total_ms")}
        examples[str(level)] = {"official": official, "found": found,
                                "official_minus_found": savings}
        if level in (7, 8):
            examples[str(level)].update(diagram_state(model, scores["Attention", level]))

    p7 = placements["Attention", 7]
    transfer = model.evaluate(p7, 8)
    comparison = {"feasible": transfer is not None,
                  "same_as_stored_level8": p7 == placements["Attention", 8]}
    if transfer is not None:
        level7 = scores["Attention", 7]
        changes = operator_changes(model, level7, transfer)
        qkv = {"Q_Wq_attn", "K_Wk_attn", "V_Wv_attn"}
        comparison.update({
            "level8_minus_level7_ms": round(transfer.latency - level7.latency, 6),
            "qkv_projections_increase_ms": round(sum(row["after_minus_before_ms"] for row in changes
                                                     if row["node"] in qkv), 6),
            "operator_changes": changes,
        })
    return {"placements_by_level": examples,
            "level6_official_to_found_operator_changes":
                operator_changes(model, baselines["Attention", 6], scores["Attention", 6]),
            "level7_placement_at_8": comparison}


def analyze(results):
    """Re-evaluate every archived candidate and official baseline before deriving evidence."""
    from src.placement import PlacementModel
    from src.run_bnb import BLOCKS, load_placement

    with (results / "bnb_search.csv").open(encoding="utf-8", newline="") as stream:
        rows = index_cases(csv.DictReader(stream))
    details = index_cases(json.loads((results / "bnb_search.json").read_text(encoding="utf-8")))
    models = {block: PlacementModel(*empty()) for block, (empty, _) in BLOCKS.items()}
    placements, scores, baselines = {}, {}, {}
    for key, row in rows.items():
        block, level = key
        model = models[block]
        placements[key] = load_placement(details[key])
        candidate = model.evaluate(placements[key], level)
        if candidate is None:
            raise ValueError(f"Infeasible stored placement: {key}")
        baseline = model.baseline_placement(*BLOCKS[block][1](), level)
        baselines[key] = model.evaluate(baseline, level)
        scores[key] = candidate
        check_close(candidate.latency, row["bnb_ms"], f"{key} incumbent")
        check_close(baselines[key].latency, row["baseline_ms"], f"{key} baseline")
        if (candidate.n_b1, candidate.n_b2) != (int(row["b1"]), int(row["b2"])):
            raise ValueError(f"Bootstrap counts disagree: {key}")
    return {"validated_cases": len(scores), "latency_unit": "ms (course estimate)",
            "mlp": mlp_evidence(models["MLP"], placements, scores, baselines),
            "attention": attention_evidence(models["Attention"], placements, scores, baselines)}


def main():
    """Write a deterministic JSON record of re-scoring checks and case-study derivations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/report_analysis.json"))
    args = parser.parse_args()
    try:
        report = analyze(args.results)
    except ModuleNotFoundError as error:
        if error.name != "dag_builder":
            raise
        parser.exit(1, "Re-scoring requires the course's dag_builder.py next to main.py. "
                    "To render figures from the public results, use report-figures.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {report['validated_cases']} stored cases. Output: {args.output}")


if __name__ == "__main__":
    main()
