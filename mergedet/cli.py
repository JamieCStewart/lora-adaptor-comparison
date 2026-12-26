"""Command line. Every command skips work that is already complete, and --dry-run only prints."""
import argparse
import warnings
from pathlib import Path

from mergedet import utils
from mergedet.config import load_config, run_name


def runs_of(cfg, args):
    known = {run_name(*r): tuple(r) for stage in cfg.stages.values() for r in stage}
    if unknown := set(args.run) - set(known):
        raise SystemExit(f"unknown run {sorted(unknown)}; the config has {sorted(known)}")
    return [known[r] for r in args.run]


# --- steps: (description, output that marks it done, function) ------------------------------------
# Heavy modules are imported when a step runs, so that --help and --dry-run stay fast.
def steps_prepare(cfg):
    def run():
        from mergedet.data import prepare

        utils.on_main(prepare, cfg)
    return [("prepare: index data, drop near-duplicates, write splits", "prepared/splits.json", run)]


def steps_gate0(cfg, groupings=None):
    def run():
        from mergedet.gates import enforce, gate0, gate0_path

        utils.on_main(gate0, cfg)
        for g in groupings or cfg.groupings:
            enforce(cfg, gate0_path(cfg), g)
    return [("gate0: count mixed test images, export the label check", "gates/gate0.json", run)]


def steps_gate1(cfg):
    def run():
        from mergedet.gates import enforce, gate1, gate_path

        gate1(cfg)
        enforce(cfg, gate_path(cfg, "gate1"))
    return [("gate1: base AP on COCO val2017, training speed and memory", "gates/gate1.json", run)]


def steps_pilot(cfg):
    def run():
        from mergedet.gates import enforce, gate_path, pilot

        pilot(cfg)
        enforce(cfg, gate_path(cfg, "gate2"))
    return [(f"pilot: {len(cfg.pilot.learning_rates)} learning rates, {cfg.pilot.steps} steps each, then gate2",
             "gates/gate2.json", run)]


def steps_train(cfg, g, s):
    def run():
        from mergedet.train import train_run

        train_run(cfg, g, s)
    return [(f"train {run_name(g, s)}: A, B ({cfg.train.steps} steps) and joint ({cfg.train.joint_steps} steps)",
             f"runs/{run_name(g, s)}/joint/result.json", run)]


def steps_merge(cfg, g, s):
    def run():
        from mergedet.gates import enforce
        from mergedet.merging import gate3_path, merge

        utils.on_main(merge, cfg, g, s)
        enforce(cfg, gate3_path(cfg, g, s))
    return [(f"merge {run_name(g, s)}: gate3 and the merged adapters", f"gates/gate3_{run_name(g, s)}.json", run)]


def steps_evaluate(cfg, g, s, split):
    def run():
        from mergedet.evaluate import evaluate

        evaluate(cfg, g, s, split)
    done = "tuning.json" if split == "val" else "latency.json"
    what = "predictions, merge weight, cut-offs" if split == "val" else "all arms (needs freeze)"
    return [(f"evaluate {run_name(g, s)} on {split}: {what}", f"runs/{run_name(g, s)}/{done}", run)]


def steps_freeze(cfg, g, s):
    def run():
        from mergedet.lock import freeze

        utils.on_main(freeze, cfg, g, s)
    return [(f"freeze {run_name(g, s)}: write the manifest that unlocks its test splits", f"freeze/{run_name(g, s)}.json", run)]


def steps_report(cfg):
    def run():
        from mergedet.report import report

        utils.on_main(report, cfg)
    return [("report: metrics, tables, chart, decision", "report/report.md", run)]


def steps_stage(cfg, stage):
    runs = [tuple(r) for r in cfg.stages[stage]]
    steps = steps_prepare(cfg) + steps_gate0(cfg, [g for g, _ in runs]) + steps_gate1(cfg) + steps_pilot(cfg)
    for g, s in runs:
        steps += (steps_train(cfg, g, s) + steps_merge(cfg, g, s) + steps_evaluate(cfg, g, s, "val")
                  + steps_freeze(cfg, g, s) + steps_evaluate(cfg, g, s, "test"))
    return steps + steps_report(cfg)


def execute(cfg, steps, dry_run):
    for text, marker, run in steps:
        if dry_run:
            path = Path(cfg.paths.output) / marker
            print(f"[{'done ' if path.exists() else 'to do'}] {text} -> {path}")
        else:
            utils.log.info("== %s", text)
            run()


# --- parser --------------------------------------------------------------------------------------
def synth_steps(cfg, args):
    def run():
        from mergedet.synth import make_synthetic

        utils.on_main(make_synthetic, args.out, cfg.groupings)
    return [("synth: write the synthetic dataset", Path(args.out).absolute() / "DIOR", run)]


def per_run(fn):
    return lambda cfg, args: [step for r in runs_of(cfg, args) for step in fn(cfg, *r)]


COMMANDS = {
    "synth": ("write the synthetic dataset", synth_steps),
    "prepare": ("index the data, drop near-duplicates, write the splits", lambda c, a: steps_prepare(c)),
    "gate0": ("count mixed test images, export images for the label check", lambda c, a: steps_gate0(c)),
    "gate1": ("base AP on COCO val2017, training speed and memory", lambda c, a: steps_gate1(c)),
    "pilot": ("choose the learning rate on val, then gate2", lambda c, a: steps_pilot(c)),
    "train": ("train adapters A, B and joint of a run", per_run(steps_train)),
    "merge": ("gate3 and the merged adapters of a run", per_run(steps_merge)),
    "freeze": ("write the manifest that unlocks a run's test splits", per_run(steps_freeze)),
    "evaluate": ("raw predictions of every arm of a run",
                 lambda c, a: [s for r in runs_of(c, a) for s in steps_evaluate(c, *r, a.split)]),
    "report": ("metrics, tables, chart and decision", lambda c, a: steps_report(c)),
    "run-stage": ("everything for a stage: 1 = grouping 1, 2 = groupings 2 and 3, 3 = the second seed",
                  lambda c, a: steps_stage(c, a.stage)),
}


def parser():
    p = argparse.ArgumentParser(prog="mergedet", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, (text, _) in COMMANDS.items():
        s = sub.add_parser(name, help=text, description=text)
        s.add_argument("--config", default="configs/synthetic.yaml" if name == "synth" else "configs/dior.yaml")
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
        s.add_argument("--dry-run", action="store_true", help="print what would run, and do nothing")
        if name == "synth":
            s.add_argument("--out", default="data/synthetic")
        if name in ("train", "merge", "freeze", "evaluate"):
            s.add_argument("--run", nargs="+", default=["g1_s0"], metavar="gN_sM", help="runs, default g1_s0")
        if name == "evaluate":
            s.add_argument("--split", choices=("val", "test"), required=True)
        if name == "run-stage":
            s.add_argument("stage", type=int, choices=(1, 2, 3))
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = load_config(args.config, args.set)
    warnings.filterwarnings("ignore", message=".*(use_reentrant|lr_scheduler).*")
    if not args.dry_run:
        utils.init_processes()
    execute(cfg, COMMANDS[args.command][1](cfg, args), args.dry_run)
