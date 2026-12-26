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
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    utils.init_processes()
    args.fn(load_config(args.config, args.set), args)
