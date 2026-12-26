"""Command line. Each command skips work that is already complete."""
import argparse

from mergedet import utils
from mergedet.config import load_config


def cmd_synth(cfg, args):
    from mergedet.synth import make_synthetic

    if args.dry_run:
        return print(f"would write the synthetic dataset to {args.out}")
    make_synthetic(args.out, cfg.groupings)
    print(f"synthetic dataset written to {args.out}")


def cmd_prepare(cfg, args):
    from mergedet.data import prepare

    if args.dry_run:
        return print(f"would index {cfg.paths.dior} and {cfg.paths.coco_annotations} and write splits to "
                     f"{cfg.paths.output}/prepared")
    utils.on_main(prepare, cfg)


def cmd_gate0(cfg, args):
    from mergedet.gates import gate0, gate0_path

    if args.dry_run:
        return print(f"would count mixed test images and write {gate0_path(cfg)} and label_check/")
    utils.on_main(gate0, cfg)


def parser():
    p = argparse.ArgumentParser(prog="mergedet", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help, config="configs/dior.yaml"):
        s = sub.add_parser(name, help=help)
        s.add_argument("--config", default=config)
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
        s.add_argument("--dry-run", action="store_true", help="print what would run, and do nothing")
        s.set_defaults(fn=fn)
        return s

    add("synth", cmd_synth, "write the synthetic dataset", "configs/synthetic.yaml").add_argument(
        "--out", default="data/synthetic")
    add("prepare", cmd_prepare, "index the data, drop near-duplicates, write the splits")
    add("gate0", cmd_gate0, "count mixed test images and export images for the label check")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    utils.init_processes()
    args.fn(load_config(args.config, args.set), args)
