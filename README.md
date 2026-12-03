# Automated Bootstrapping Placement for Encrypted Inference

CS5491 Artificial Intelligence, Group G003 — Xinghang ZENG, Chengyu BIE, and Weijia ZHANG.

In CKKS-style encrypted inference every multiplication consumes a ciphertext level, and an
expensive Bootstrap must refresh the ciphertext once the levels run out. This repository
solves the course's placement task: for the supplied MLP and Attention blocks and every input
level 0–14, insert Bootstrap1, Bootstrap2 and Modswitch operations on the DAG edges so that
every operator has enough levels while the estimated inference latency is as low as possible.

The project compares two search methods.

- **Milestone** — reproduce the course baselines and improve the official MLP placement with
  a single-edge local search (all 15 input levels, 3.6–18.4% saved).
- **Final** — a branch-and-bound solver with a certified, admissible lower bound. It beats the
  milestone local search at all 15 MLP levels (best 21,911.66 ms at level 14) and improves
  three Attention levels (best 51,642.57 ms at level 6). Whenever a time or node budget stops
  the search, the result carries a certified global lower bound and an optimality gap.
  The solver certifies a placement as optimal when it can rule out every cheaper placement.

The reported latencies are estimates from the course cost model. The original search ran on a
Ryzen 7 8845H CPU with Python 3.11.3. Tag [`final-report-v2`](https://github.com/momojijinosucced/cs5491-bootstrapping-placement/tree/final-report-v2) contains the five-page report,
its separate references page and the code for the reported analysis. Download the
[final PDF](reports/CS5491_Project_Final.pdf) or the [editable Word report](reports/CS5491_Project_Final.docx).
The original experiments and four-page report generator are archived at
[tag `final`](https://github.com/momojijinosucced/cs5491-bootstrapping-placement/tree/c961c3e5cbc2b12f357ed136bb063b1cd7f74f9b).

## Repository layout

- `main.py` — the single entry point; every task below is `python main.py <command>`.
- `src/` — all implementation: the placement model, the milestone local search, the
  branch-and-bound solver and its exhaustive oracle, the experiment drivers, and the
  figure/report builders.
- `tests/` — 19 regression tests.
- `results/` — experiment artifacts (CSV/JSON/PNG) that the report builders read.
- `reports/` — Word and PDF copies of the final report.
- `README.md`, `requirements.txt` — this file and the dependency pin.

## Setup

Run these commands from the repository root. Python 3.11 or newer (the final experiments
used 3.11.3, the milestone 3.12.7) and Matplotlib 3.9.2:

```sh
python -m venv .venv
```

Activate the environment: run `./.venv/Scripts/Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` on macOS/Linux. Then install the dependency:

```sh
python -m pip install -r requirements.txt
```

The public [results directory](results/) contains the search records and saved placements.
To re-score placements or repeat the experiments, obtain the course's `dag_builder.py` from
Canvas under Files → Project → Automated Bootstrapping Placement and put it beside
`main.py`. Canvas supplies this file separately. It defines the graphs, official placements
and reference latency model. With it, all 19 solver regression tests run. Without it, nine
synthetic-graph tests run and the ten course-dependent tests are skipped.

## Regenerate the report figures from a public checkout

After installing the Python dependency, run the following command from the repository root.
It reads the archived [30-case CSV](results/bnb_search.csv) and the
[scored graph records](results/report_analysis.json) and writes three PNG files in a few
seconds. This step works without Canvas access.

```sh
python main.py report-figures --results results --out results/figures
```

For the report's Times New Roman typeface, pass `--fonts DIR` if the fonts are outside the
system font directory. The public results also contain the records for all four tables.

With the course's `dag_builder.py` beside `main.py`, these commands run the solver tests
and independently re-score the 30 saved placements and their official baselines. The JSON
includes the MLP level-13 feasibility check, per-operator Attention costs and scored edges.
These checks take a few seconds.

```sh
python main.py test
python main.py report-analysis --results results --output results/report_analysis.json
```

| Report exhibit | Evidence to inspect |
| --- | --- |
| Table 1. Search budget | For MLP level 6 and Attention level 9, compare `budget_*_t10.csv` and `budget_*_t300.csv` with the 60 s rows in `bnb_search.csv`. |
| Table 2. All levels | `bnb_search.csv` gives latency, bootstrap counts, depth, budget and utilization for both blocks at levels 0–14. |
| Table 3. MLP placements | `baselines.csv`, `mlp_search.csv` and `bnb_search.csv` give official, local-search and two-pass results at levels 6 and 14. |
| Table 4. Attention cost breakdown | Re-score `bnb_search.json` and the official graph to separate bootstrap and original-operator costs. At level 6 these savings are 28.23 ms and 1,887.37 ms. |
| Figure 1. Latency savings | `latency_savings.png` compares all 30 cases with their official baselines. |
| Figure 2. MLP placement | `mlp_placements.png` shows the full graph and the entrance B1 that differs between levels 6 and 14. |
| Figure 3. Attention subgraph | `attention_detail.png` shows how the inputs to the Q, K and V projections and the query–key product change between levels 7 and 8. |

## Repeat the two-pass search and budget experiment

The commands below write new experiment records under `results/`. Use a fresh checkout to
keep the archived records for comparison. The shell examples use a backslash for line
continuation. In PowerShell, enter each command on one line.

```sh
# 1. Regression tests: 19 tests, about 2 s.
python main.py test

# 2. Milestone benchmark (seeds and baselines; also writes results/mlp_search.csv):
#    about 6 s including plots.
python main.py benchmark --output-dir results

# 3. Branch-and-bound, pass 1 (official + local-search seeds): 30 cases x 60 s,
#    about 30 minutes. Writes results/bnb_pass1.csv and .json.
python main.py bnb --block both --levels 0-14 --time-budget 60 --node-budget 200000 \
    --output results/bnb_pass1.csv

# 4. Pass 2 (adds every pass-1 placement as a cross-level seed): same budget,
#    about 30 minutes. Writes results/bnb_search.csv and .json — the report's numbers.
python main.py bnb --block both --levels 0-14 --time-budget 60 --node-budget 200000 \
    --seed-pool results/bnb_pass1.json --output results/bnb_search.csv

# 5. Budget sensitivity (report Table 1): two cases at 10 s and 300 s, about 12 minutes.
#    Each run re-seeds from the pass-2 placements. Writes results/budget_*.csv.
python main.py bnb --block MLP --levels 6 --time-budget 10 \
    --seed-pool results/bnb_search.json --output results/budget_mlp6_t10.csv
python main.py bnb --block MLP --levels 6 --time-budget 300 --node-budget 200000 \
    --seed-pool results/bnb_search.json --output results/budget_mlp6_t300.csv
python main.py bnb --block Attention --levels 9 --time-budget 10 \
    --seed-pool results/bnb_search.json --output results/budget_attn9_t10.csv
python main.py bnb --block Attention --levels 9 --time-budget 300 --node-budget 200000 \
    --seed-pool results/bnb_search.json --output results/budget_attn9_t300.csv

# 6. Optional full placement diagrams for individual cases, about 5 s.
python main.py figures --results results --out results/figures \
    --cases MLP:6 MLP:14 Attention:6 Attention:7
```

After the sweep, rerun `report-analysis` and `report-figures` above to use the new placements.
The original experiment produced the values below. The CSVs record solver wall time separately.

| Case | Official (ms) | Branch-and-bound (ms) | B1/B2 | Certified LB (ms) | Gap |
| --- | ---: | ---: | :---: | ---: | ---: |
| MLP L=0 | 28,129.69 | 26,070.02 | 4/4 | 15,818.66 | 39.3% |
| MLP L=6 | 28,130.65 | 26,070.98 | 4/4 | 10,646.14 | 59.2% |
| MLP L=14 | 28,131.93 | 21,911.66 | 0/4 | 10,646.14 | 51.4% |
| Attention L=6 | 53,558.17 | 51,642.57 | 4/12 | 20,357.33 | 60.6% |
| Attention L=9 | 53,558.17 | 53,558.17 (tie) | 9/8 | 20,357.33 | 62.0% |

The complete 30-row record is [bnb_search.csv](results/bnb_search.csv). A fresh search may
visit different numbers of nodes before the wall-clock cutoff and may return a different
incumbent or bound. The archived placements give fixed inputs for re-scoring the reported values.

## Reproduce the milestone

```sh
python main.py test
python main.py benchmark --output-dir results
```

The search accepts up to five moves per input level. When two outgoing edges share the same
inserted operations, the evaluator charges for the common prefix once.

| Output | Contents |
| --- | --- |
| `results/baselines.csv` | 30 rows: both official placements at each input level. |
| `results/mlp_search.csv` | 15 rows: MLP local-search results by input level. |
| `results/mlp_search_details.json` | MLP placements and accepted moves for every input level. |
| `results/mlp_comparison.png` | Baseline versus search for all MLP input levels. |
| `results/mlp_l0.png`, `results/mlp_l14.png` | Resulting placements at the two representative input levels. |
| `results/summary.json` | Run summary. |

For a shorter run over three representative levels:

```sh
python main.py benchmark --levels 0 6 14 --output-dir results-smoke --no-plots
```

Milestone check numbers: local search beats the official placement at all 15 MLP levels
(3.63–3.64% for levels 0–13, 18.42% at level 14 where the first bootstrap can be removed);
the Attention baseline is 53,558.17 ms at every level.

## Export the reports

```sh
python main.py report-final --out CS5491_Project_Final.pdf
```

The default source is `reports/CS5491_Project_Final.docx`. Supply `--source PATH` to export an
edited copy. Export requires an installed copy of Word or WPS on Windows, or LibreOffice.
The final Word document contains three embedded figures, four tables and a separate
references page. If you repeat the experiments
with different results, update the tables and replace the corresponding images in your Word
document before exporting it.

To rebuild the two-page milestone PDF from its benchmark records, install ReportLab and run
the separate milestone command. It accepts `--authors` and an optional `--fonts` directory
containing the Times New Roman font files.

```sh
python -m pip install reportlab==4.4.9
python main.py report-milestone --out CS5491_Project_Milestone.pdf
```

## Code map

- `main.py`: Single entry point for the tests, benchmarks, search, re-scoring, figures and
  report commands. Use `python main.py --help` to list them.
- `src/placement.py`: Represents and validates edge insertion chains and compiles them into a
  graph for evaluation. `candidate_chains` and `decision_edges` define the search domain and
  branching order shared by every solver.
- `src/solver.py`: Milestone local search — cost-reducing, feasible single-edge changes to the
  MLP placement.
- `src/branch_and_bound.py`: Exact branch-and-bound search over edge chains. The pruning lower
  bound is admissible (interval propagation + cheapest achievable operator costs + shared
  bootstrap accounting + forced-future-bootstrap cover); an optional node/time budget stops
  the search, which then reports the certified global lower bound and the optimality gap.
- `src/exhaustive.py`: Enumerates every feasible completion of a partial state on small graphs;
  the oracle used to verify the branch-and-bound solver and its bound.
- `src/benchmark.py`: Milestone benchmark — tables, figures, and placements.
- `src/run_bnb.py`: Branch-and-bound runs on both blocks under published time and node budgets.
  Seeds: official placement, milestone local search (MLP), and any earlier run's placements
  via `--seed-pool` (cross-level multi-start). Writes one CSV row per case plus JSON details.
- `src/make_figures.py`: Renders annotated placement diagrams for selected result rows.
- `src/report_analysis.py`: Validates stored placements against the scorer and derives the report's case studies.
- `src/report_figures.py` and `src/report_diagrams.py`: Plot Figures 1–3 from the archived scores.
- `src/export_final_report.py`: Exports the editable final manuscript using a local office renderer.
- `src/build_report.py`: Builds the two-page milestone report PDF from the benchmark outputs.
- `tests/`: 19 regression tests. `tests/test_bnb.py` cross-checks the solver and its bound
  against exhaustive enumeration on small graphs (runs without the course file, scored by
  `tests/fake_dag_builder.py`); `tests/test_real_bound.py` repeats the leaf-exactness and
  admissibility checks against the real latency curves; `tests/test_milestone.py` checks
  placement semantics against the course scorer and skips itself when `dag_builder.py` is
  missing.
