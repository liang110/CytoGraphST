"""Command-line interface for LUAD dual-space training, evaluation and synthetic smoke testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
from cytographst.luad_runner import (
    PATIENTS,
    SEEDS,
    Fold,
    evaluate,
    fit,
    load_fields,
    load_trained_run,
    smoke,
    write_json,
)


def main() -> None:
    cli = argparse.ArgumentParser(description="CytoGraphST LUAD dual-space training and evaluation at reference centroids")
    commands = cli.add_subparsers(required=True, dest="cmd")
    for cmd in ("smoke", "train", "evaluate"):
        p = commands.add_parser(cmd)
        p.add_argument("--test", choices=PATIENTS, default="P11")
        p.add_argument("--seed", choices=SEEDS, type=int, default=42)
        p.add_argument("--manifests", type=Path, default=ROOT / "manifests/folds")
        p.add_argument("--threads", type=int, default=3)
        p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
        if cmd != "smoke":
            p.add_argument("--data", type=Path, required=True, help="Directory containing P11..P24 field caches")
            p.add_argument("--run", type=Path, required=True, help="Run output directory")
        if cmd == "train":
            p.add_argument("--priors-mode", choices=("estimate", "fold_manifest"), default="estimate")
            p.add_argument("--wape-ceiling", type=float, default=None)
            p.add_argument("--pcc-floor-anchor", type=float, default=None)
            p.add_argument("--max-epochs", type=int, default=45)
        if cmd == "evaluate":
            p.add_argument("--output", type=Path, default=None)

    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    fold = Fold(args.manifests, args.test)

    if args.cmd == "smoke":
        print(json.dumps(smoke(fold, args.seed, args.device), indent=2))
        return
    if args.cmd == "train":
        summary = fit(
            fold,
            args.data,
            args.run,
            args.seed,
            args.device,
            priors_mode=args.priors_mode,
            wape_ceiling=args.wape_ceiling,
            pcc_floor_anchor=args.pcc_floor_anchor,
            max_epochs=args.max_epochs,
        )
        print(json.dumps(summary, indent=2))
        return

    model, eval_adj, eval_morph_stats, eval_median, _ = load_trained_run(fold, args.run, args.seed)
    fields = load_fields(args.data, fold, fold.test, "test", morph_stats=eval_morph_stats)
    scores = evaluate(model.to(args.device), fields, fold, args.device, median=eval_median, adj=eval_adj)
    report = dict(test=args.test, seed=args.seed, **scores)
    if args.output is not None:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
