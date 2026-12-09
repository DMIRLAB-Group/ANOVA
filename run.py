"""Reproduce the paper using fixed settings and reporting seeds."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "6")

import numpy as np
from threadpoolctl import threadpool_limits

from anova import fit_model
from anova.selection import FAMILIES, select_family
from anova.semi_synthetic import V6SemiSyntheticConfig, generate_v6_semi_synthetic_dataset
from anova.stress import generate as generate_stress
from anova.synthetic import V6FormalDGPConfig, generate_v6_formal_dataset

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = (
    "table1_synthetic", "table1_semi", "table2", "table3", "stress",
    "selection_table1", "selection_table2",
)


def read_config(name):
    with (ROOT / "configs" / (name + ".json")).open(encoding="utf-8") as handle:
        return json.load(handle)


def jobs(experiment):
    if experiment == "stress":
        config = read_config("stress")
        return [dict(case="stress_" + str(r).replace(".", "p"), severity=r,
                     configs={"adjacent": config}) for r in (0., .4, .7, .9, .98)]

    if experiment.startswith("table1") or experiment == "selection_table1":
        table = "table1"
    elif experiment in ("table2", "selection_table2"):
        table = "table2"
    else:
        table = "table3"

    result = []
    for case, value in read_config(table).items():
        if experiment == "table1_synthetic" and not case.startswith("k_"):
            continue
        if experiment == "table1_semi" and case.startswith("k_"):
            continue
        candidates = value if table == "table2" else {value["family"]: value}
        if experiment == "selection_table1":
            candidates = {f: dict(copy.deepcopy(value), family=f) for f in FAMILIES}
        if experiment.startswith("selection"):
            result.append(dict(case=case, configs=candidates, selected=True))
        else:
            result.extend(dict(case=case, configs={f: cfg}) for f, cfg in candidates.items())
    return result


def get_data(job, seed, data_root):
    case = job["case"]
    if case in ("ihdp", "news", "mimic"):
        config = V6SemiSyntheticConfig(dataset=case, seed=seed)
        return generate_v6_semi_synthetic_dataset(config, data_root)
    if case.startswith("stress_"):
        return generate_stress(job["severity"], seed, n=1000, n_test=256,
                               n_eval_points=512, k=5)

    config = dict(n_samples=1000, n_test=256, n_eval_points=512, t_dim=5,
                  rho=.7, alpha_adj=1., alpha_nonadj=0., noise_std=.5, seed=seed)
    if case.startswith("k_"):
        config["t_dim"] = int(case[2:])
    elif case.startswith("rho_"):
        config["rho"] = float(case[4:].replace("p", "."))
    elif case.startswith("adj_"):
        adj, nonadj = case.split("__")
        config.update(alpha_adj=float(adj[4:].replace("p", ".")),
                      alpha_nonadj=float(nonadj[7:].replace("p", ".")))
    return generate_v6_formal_dataset(V6FormalDGPConfig(**config))


def save_results(directory, records):
    with (directory / "seed_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case", "method", "family", "seed", "mise", "miae"))
        writer.writeheader()
        writer.writerows(records)

    groups = {}
    for record in records:
        groups.setdefault((record["case"], record["method"]), []).append(record)
    summary = []
    for (case, method), values in sorted(groups.items()):
        mise = [r["mise"] for r in values]
        summary.append(dict(case=case, method=method, seeds=len(values),
                            mise_mean=float(np.mean(mise)),
                            mise_sd=float(np.std(mise, ddof=1)) if len(mise) > 1 else ""))
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case", "method", "seeds", "mise_mean", "mise_sd"))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--seeds", type=int, nargs="+", help="Default: 0..9; Stress: 15401..15410")
    parser.add_argument("--cases", nargs="+", help="Run a subset of the fixed settings")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, help="Run a subset of Table 2 families")
    parser.add_argument("--second-stage", choices=("paper", "linear", "polynomial"), default="paper")
    args = parser.parse_args()

    seeds = args.seeds
    if seeds is None:
        seeds = list(range(15401, 15411) if args.experiment == "stress" else range(10))
    if len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        parser.error("Seeds must be distinct nonnegative integers")
    tasks = jobs(args.experiment)
    if args.cases:
        if set(args.cases) - {j["case"] for j in tasks}:
            parser.error("Unknown case in --cases")
        tasks = [j for j in tasks if j["case"] in args.cases]
    if args.families:
        if args.experiment != "table2":
            parser.error("--families applies only to table2")
        tasks = [j for j in tasks if next(iter(j["configs"])) in args.families]

    suffix = "" if args.second_stage == "paper" else "_" + args.second_stage
    directory = args.output / (args.experiment + suffix)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    summary = []
    with threadpool_limits(limits=6):
        for job in tasks:
            for seed in seeds:
                configs = copy.deepcopy(job["configs"])
                if args.second_stage != "paper":
                    learner = "pure_linear" if args.second_stage == "linear" else {
                        "name": "polynomial", "params": {"degree": 2, "alpha": 1.}}
                    for config in configs.values():
                        config["second_stage_by_block_dim"].update({"1": learner, "2": learner})
                method = "selected" if job.get("selected") else next(iter(configs))
                print(f"FIT {job['case']} {method} seed={seed}", flush=True)
                data = get_data(job, seed, args.data_root)
                X, T, y = (data["train"][key] for key in ("X", "T", "y"))
                choice = select_family(X, T, y, configs, seed) if job.get("selected") else None
                family = choice["selected"] if choice else method
                model = fit_model(X, T, y, configs[family], seed)
                prediction = np.asarray(model.predict_surface(data["test"]["X"], data["test"]["T_eval"]))
                truth = data["test"]["mu_surface"]
                if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                    raise ValueError("Invalid surface prediction")
                records.append(dict(case=job["case"], method=method, family=family, seed=seed,
                                    mise=float(np.mean((prediction - truth) ** 2)),
                                    miae=float(np.mean(np.abs(prediction - truth)))))
                summary = save_results(directory, records)
                print(f"DONE MISE={records[-1]['mise']:.9f}", flush=True)
                del model, data

    for row in summary:
        sd = "n/a" if row["mise_sd"] == "" else f"{row['mise_sd']:.6f}"
        print(f"{row['case']} {row['method']}: {row['mise_mean']:.6f} +/- {sd} (n={row['seeds']})")


if __name__ == "__main__":
    main()
