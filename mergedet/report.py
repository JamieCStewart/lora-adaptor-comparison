"""Metrics, tables and chart from the raw predictions. Needs no GPU and no images."""
import time
from pathlib import Path

import numpy as np

from mergedet import metrics as M
from mergedet.config import group_names, run_name
from mergedet.data import Prepared
from mergedet.evaluate import (
    CORE_ARMS,
    PRIMARY,
    exploratory_states,
    headline_prompt,
    match_arm,
    plan,
    pred_path,
)
from mergedet.lock import changes, require_frozen
from mergedet.train import run_dir
from mergedet.utils import completed, log, provenance, read_json, sha, write_json

LABELS = {
    "base": "Base model", "A": "Specialist A", "B": "Specialist B", "routed": "Routed (two passes)", "joint": "Joint",
    PRIMARY: "Exact merge 0.5/0.5 (primary)", "merge_1": "Exact merge 1/1", "A_half": "A at half strength",
    "B_half": "B at half strength", "tuned": "Exact merge, weight tuned on val", "linear": 'PEFT "linear" 0.5/0.5',
    "ties": "TIES", "dare": "DARE (mean of draws)",
}
KINDS = ("A_only", "B_only", "mixed")


# --- metrics of one run --------------------------------------------------------------------------
def run_metrics_path(cfg, grouping, seed):
    return run_dir(cfg, grouping, seed) / "metrics.json"


def tested(cfg, grouping, seed):
    """Have all test predictions of this run been written?"""
    try:
        weight = require_frozen(cfg, grouping, seed)["tuned_merge_weight"]
    except (RuntimeError, FileNotFoundError) as e:
        log.info("%s is not in the report: %s", run_name(grouping, seed), e)
        return False
    return all(pred_path(cfg, grouping, seed, "test", kind, state, name).with_suffix(".json").exists()
               for state, jobs in plan(cfg, "test", weight).items() for kind, name in jobs)


def run_metrics(cfg, prep, grouping, seed):
    frozen, path = require_frozen(cfg, grouping, seed), run_metrics_path(cfg, grouping, seed)
    settings = {"frozen": sha(frozen)}
    if completed(path, settings):
        return read_json(path)
    started = time.time()
    a, b = group_names(cfg, grouping)
    names, least = a + b, cfg.metrics.min_denominator

    def match(kind, arm, prompt):
        return match_arm(cfg, prep, grouping, seed, "test", kind, arm, prompt)

    def summary(ap, classes):
        """ap: [threshold, class]."""
        ap50, ap_all = ap[0], ap.mean(0)
        out = {"ap50": M.mean_ap(ap50), "ap": M.mean_ap(ap_all),
               "per_class": {c: {"ap50": x, "ap": y} for c, x, y in zip(classes, ap50, ap_all, strict=True)}}
        if classes == names:
            out |= {"ap50_A": M.mean_ap(ap50, names, a), "ap50_B": M.mean_ap(ap50, names, b)}
        return out

    # AP of every arm, image set and prompt; and AP50 of the bootstrap resamples for the headline prompts.
    weights = {k: M.resample_weights(len(prep.eval_set(grouping, "test", k)), cfg.bootstrap.resamples, cfg.bootstrap.seed + i)
               for i, k in enumerate(KINDS)}
    results, point, boot, both_found = {}, {}, {}, {}
    for kind in KINDS:
        for arm in CORE_ARMS:
            for prompt in ("eight", "four"):
                m = match(kind, arm, prompt)
                ap = m.ap()
                results.setdefault(kind, {}).setdefault(prompt, {})[arm] = summary(ap, names)
                if prompt == headline_prompt(arm):
                    point[kind, arm], boot[kind, arm] = ap[0], m.ap50_resampled(weights[kind])
                    if kind == "mixed":
                        both_found[arm] = m.both_found(a, b, frozen["cutoffs"][arm])
    exploratory = {"tuned": [], "linear": [], "ties": [], "dare": []}
    for state in exploratory_states(cfg, frozen["tuned_merge_weight"]):
        m = match("mixed", state, "eight")
        key = "dare" if state.startswith("dare_") else "tuned" if state.startswith("merge_") else state
        exploratory[key].append((m.ap(), m.ap50_resampled(weights["mixed"])))
    for arm, draws in exploratory.items():  # several draws only for DARE: average their APs
        ap, resampled = (np.mean([d[i] for d in draws], 0) for i in (0, 1))
        results["mixed"].setdefault("exploratory", {})[arm] = summary(ap, names)
        point["mixed", arm], boot["mixed", arm] = ap[0], resampled
    for kind in ("other", "coco"):
        for arm in CORE_ARMS:
            m = match(kind, arm, None)
            results.setdefault(kind, {})[arm] = summary(m.ap(), m.classes)

    def metric(formula):
        """Point value and interval of a formula of AP50. formula(get), with get(kind, arm, classes=None)."""
        def reader(table):
            return lambda kind, arm, subset=None: M.mean_ap(table[kind, arm], names, subset)
        return {"value": M.shown(formula(reader(point)))} | M.interval(formula(reader(boot)))

    def kept(arm):
        return metric(lambda ap: M.gain_kept(ap("mixed", "base"), ap("mixed", arm), ap("mixed", "routed"), least))

    def by_kind(ap, arm):
        return {k: ap(k, arm) for k in KINDS}

    ap50_four = {arm: results["mixed"]["four"][arm]["ap50"] for arm in ("base", PRIMARY, "routed")}
    out = {
        "grouping": grouping, "seed": seed, "synthetic": cfg.synthetic, "ap": results,
        "gain_kept": {arm: kept(arm) for arm in (PRIMARY, "merge_1", "joint", *exploratory)},
        "gain_kept_four_names": M.shown(M.gain_kept(ap50_four["base"], ap50_four[PRIMARY], ap50_four["routed"], least)),
        "routed_minus_merged": metric(lambda ap: ap("mixed", "routed") - ap("mixed", PRIMARY)),
        "interference": {
            f"{side} on {kind}": metric(lambda ap, s=side, k=kind, c=cls: M.interference(ap(k, f"{s}_half", c), ap(k, PRIMARY, c)))
            for side, cls in (("A", a), ("B", b)) for kind in ("mixed", f"{side}_only")},
        "redundancy": {
            "A achieves of B's gain": metric(lambda ap: M.redundancy(*(ap("mixed", s, b) for s in ("base", "A", "B")), least)),
            "B achieves of A's gain": metric(lambda ap: M.redundancy(*(ap("mixed", s, a) for s in ("base", "B", "A")), least))},
        "extra_mixed_loss": metric(lambda ap: M.extra_mixed_loss(by_kind(ap, "routed"), by_kind(ap, PRIMARY))),
        "both_found": both_found, "cutoffs": frozen["cutoffs"],
        "coco_ap_change": {arm: results["coco"][arm]["ap"] - results["coco"]["base"]["ap"] for arm in CORE_ARMS},
        "tuned_merge_weight": frozen["tuned_merge_weight"], "learning_rate": frozen["learning_rate"],
        "images": {k: len(prep.eval_set(grouping, "test", k)) for k in (*KINDS, "other", "coco")},
    }
    for r in out["redundancy"].values():
        r["flag"] = r["value"] != M.UNDEFINED and r["value"] > cfg.metrics.redundancy_flag
    out = _plain(out)
    write_json(path, out | {"settings_hash": sha(settings), "provenance": provenance(cfg, seed, started)})
    return out


def _plain(x):
    """NaN to null, numpy to Python."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_plain(v) for v in x]
    if isinstance(x, float | np.floating):
        return None if np.isnan(x) else float(x)
    return x


# --- tables --------------------------------------------------------------------------------------
def _num(x, digits=1):
    return "-" if x is None else x if isinstance(x, str) else f"{x:.{digits}f}"


def _metric(m, scale=1, unit=""):
    if m["value"] == M.UNDEFINED:
        return M.UNDEFINED
    ends = m["interval"]
    text = f"{scale * m['value']:.1f}{unit}"
    if ends is None:
        return f"{text} (no interval: undefined in {100 * m['undefined_share']:.0f}% of resamples)"
    return f"{text} [{scale * ends[0]:.1f}, {scale * ends[1]:.1f}]"


def _table(header, rows):
    return "\n".join(["| " + " | ".join(map(str, r)) + " |" for r in [header, ["---"] * len(header), *rows]]) + "\n"


def _run_section(r, latency):
    ap, four, out = r["ap"], r["gain_kept_four_names"], []
    n = r["images"]
    out.append(f"## Grouping {r['grouping']}, seed {r['seed']}\n")
    out.append("Test images: " + ", ".join(f"{k} {v}" for k, v in n.items()) + f". Learning rate {r['learning_rate']:g}.\n")
    out.append("### Main results\n")
    rows = [["Gain kept, primary merge", _metric(r["gain_kept"][PRIMARY], 100, "%")],
            ["Gain kept, four-name prompts for all arms", four if isinstance(four, str) else f"{100 * four:.1f}%"],
            ["Routed minus merged, mixed, AP50", _metric(r["routed_minus_merged"])],
            ["Extra mixed loss, AP50", _metric(r["extra_mixed_loss"])]]
    rows += [[f"Interference, {k}, AP50", _metric(v)] for k, v in r["interference"].items()]
    rows += [[f"Redundancy: {k}", _metric(v, 100, "%") + (" **FLAG: above limit**" if v["flag"] else "")] for k, v in r["redundancy"].items()]
    out.append(_table(["Metric", "Value [95% interval]"], rows))
    out.append("### AP50 (AP50:95) by image set\n")
    out.append("Headline prompts: all eight names, except routed, where each specialist sees its own four.\n")

    def cell(s):
        return f"{_num(s['ap50'])} ({_num(s['ap'])})"

    out.append(_table(["Arm", *KINDS, "other", "COCO", "COCO AP change", "Both found"], [
        [LABELS[arm], *(cell(ap[k][headline_prompt(arm)][arm]) for k in KINDS), cell(ap["other"][arm]), cell(ap["coco"][arm]),
         f"{r['coco_ap_change'][arm]:+.2f}", f"{100 * r['both_found'][arm]:.1f}%"] for arm in CORE_ARMS]))
    out.append("### AP50 with the other prompt\n")
    out.append("Four names in two passes, except routed, where each specialist sees all eight.\n")
    other = {arm: "eight" if headline_prompt(arm) == "four" else "four" for arm in CORE_ARMS}
    out.append(_table(["Arm", *KINDS], [[LABELS[arm], *(cell(ap[k][other[arm]][arm]) for k in KINDS)] for arm in CORE_ARMS]))
    out.append("### Mixed images: merges compared\n")
    out.append(f"The first three are core arms; the rest are exploratory. Tuned weight: {r['tuned_merge_weight']:g}.\n")
    rows = []
    for arm, g in r["gain_kept"].items():
        s = ap["mixed"]["exploratory" if arm in ap["mixed"]["exploratory"] else "eight"][arm]
        rows.append([LABELS[arm], cell(s), _num(s["ap50_A"]), _num(s["ap50_B"]), _metric(g, 100, "%")])
    out.append(_table(["Arm", "AP50 (AP50:95)", "A classes", "B classes", "Gain kept"], rows))
    out.append("### AP50 per class, mixed images\n")
    shown = ("base", "A", "B", "routed", "joint", PRIMARY)
    classes = list(ap["mixed"]["eight"]["base"]["per_class"])
    out.append(_table(["Class", *(LABELS[s] for s in shown)], [
        [c, *(_num(ap["mixed"][headline_prompt(s)][s]["per_class"][c]["ap50"]) for s in shown)] for c in classes]))
    if latency:
        out.append("### Speed\n")
        out.append("One image at a time, without the cache or file reading, on val images. LoRA layers are kept separate; "
                   "folding a merge into the base weights would make it as fast as the base model.\n")
        out.append(_table(["Arm", "Passes", "Median ms", "Peak GPU memory, GB"], [
            [LABELS[k], v["passes"], _num(v["median_ms"]), _num(v["peak_gpu_memory_gb"], 2)] for k, v in latency["arms"].items()]))
    return "\n".join(out)


def _gate_rows(cfg):
    folder, rows = Path(cfg.paths.output) / "gates", []
    for path in sorted(folder.glob("gate*.json")):
        g = read_json(path)
        detail = {
            "gate0": lambda g: "; ".join(f"grouping {k}: {v['mixed_test_images']} mixed images, largest pair {100 * v['largest_pair_share']:.0f}%"
                                         for k, v in g["groupings"].items()),
            "gate1": lambda g: f"COCO AP {g['coco_ap']:.1f} (expected {g['expected_ap']})",
            "gate2": lambda g: f"best learning rate {g['best_lr']:g}, val AP50 gain {g['gain_ap50']:.1f}",
        }.get(path.stem, lambda g: f"{sum(c['passed'] for c in g['checks'].values())} of {len(g['checks'])} merge checks hold")
        rows.append([path.stem, "pass" if g["passed"] else "**FAIL**", detail(g)])
    check = folder / "length_check.json"
    if check.exists():
        c = read_json(check)
        rows.append(["length check", "**FLAG**" if c["flag"] else "ok",
                     f"val AP50 changed by {c['rise_ap50']:+.1f} over the last {c['over_last_steps']} steps"])
    return rows


# --- chart ---------------------------------------------------------------------------------------
def chart(runs, path, synthetic, rules):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, blue = "#191919", "#666666", "#e4e4e4", "#257de0"
    fig, ax = plt.subplots(figsize=(8, 1.7 + 0.62 * len(runs)), dpi=200)
    lows, highs = [0.6], [1.05]
    for y, r in enumerate(runs):
        g = r["gain_kept"][PRIMARY]
        if g["value"] == M.UNDEFINED:
            ax.text(0.02, y, "undefined (routed gain too small)", color=soft, va="center", fontsize=9, zorder=5,
                    transform=ax.get_yaxis_transform(), bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})
            continue
        ends = g["interval"]
        if ends:
            ax.plot(ends, [y, y], color=blue, lw=2, solid_capstyle="round", zorder=3)
            lows.append(ends[0])
            highs.append(ends[1])
        ax.plot(g["value"], y, "o", ms=9, color=blue, mec="white", mew=1.5, zorder=4)
        lows.append(g["value"])
        highs.append(g["value"])
        ax.annotate(f"{100 * g['value']:.0f}%", (g["value"], y), (0, 9), textcoords="offset points", ha="center", color=ink, fontsize=9)
    pad = 0.05 * (max(highs) - min(lows))
    ax.set_xlim(min(lows) - pad, max(highs) + pad)
    ax.set_ylim(len(runs) - 0.4, -0.75)
    for x, text in ((rules.not_supported_mean, "not supported\nbelow"), (rules.supported_mean, "supported\nfrom"), (1.0, "routed")):
        ax.axvline(x, color=soft, lw=1, ls=(0, (4, 3)) if x < 1 else "-", zorder=1)
        ax.text(x, -0.8, text, color=soft, fontsize=7.5, ha="center", va="bottom")
    ax.set_yticks(range(len(runs)), [f"Grouping {r['grouping']}, seed {r['seed']}" for r in runs], color=ink, fontsize=9)
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.tick_params(colors=soft, length=0, labelsize=9)
    ax.grid(axis="x", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Share of the routed AP50 gain kept on mixed images, with 95% bootstrap interval", color=soft, fontsize=9)
    title = "Gain kept by the 0.5/0.5 merge"
    ax.set_title(f"SYNTHETIC DATA, NOT A RESULT: {title}" if synthetic else title, loc="left", color="#b3261e" if synthetic else ink,
                 fontsize=11, fontweight="bold", pad=30)
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC", transform=ax.transAxes, fontsize=44, color="#b3261e", alpha=0.10, ha="center",
                va="center", fontweight="bold", zorder=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- the report ----------------------------------------------------------------------------------
def decision(cfg, runs):
    """Uses seed 0 of every grouping. The seed 1 repeat is shown, not counted."""
    first = {r["grouping"]: r for r in runs if r["seed"] == 0}
    kept = {g: first[g]["gain_kept"][PRIMARY]["value"] if g in first else None for g in cfg.groupings}
    loss = {g: -first[g]["coco_ap_change"][PRIMARY] if g in first else None for g in cfg.groupings}
    outcome, why = M.decide(kept, loss, cfg.decision)
    return {"outcome": outcome, "why": why, "gain_kept": kept, "coco_loss": loss}


def report(cfg):
    folder = Path(cfg.paths.output) / "report"
    folder.mkdir(parents=True, exist_ok=True)
    all_runs = [tuple(r) for runs in cfg.stages.values() for r in runs]
    done = sorted(r for r in all_runs if tested(cfg, *r))
    prep = Prepared(cfg)
    runs = [run_metrics(cfg, prep, g, s) for g, s in done]
    verdict = decision(cfg, runs)
    out = ["# Does one merged LoRA keep the gains of two specialists?\n"]
    if cfg.synthetic:
        out.append("> **SYNTHETIC DATA. NOT AN EXPERIMENTAL RESULT.** This report comes from generated images and a tiny model "
                   "with random weights. It only shows that the pipeline runs. Its numbers mean nothing.\n")
    out.append(f"## Decision: {verdict['outcome']}{' (synthetic, meaningless)' if cfg.synthetic else ''}\n")
    out.append(verdict["why"][0].upper() + verdict["why"][1:] + ".\n")
    waiting = [run_name(*r) for r in all_runs if r not in done]
    if waiting:
        out.append(f"Not yet evaluated: {', '.join(waiting)}.\n")
    if runs:
        chart(runs, folder / "gain_kept.png", cfg.synthetic, cfg.decision)
        out.append("![Gain kept per run with 95% intervals](gain_kept.png)\n")
    out.append("## Gates\n")
    out.append(_table(["Gate", "Result", "Detail"], _gate_rows(cfg)))
    for r in runs:
        latency = run_dir(cfg, r["grouping"], r["seed"]) / "latency.json"
        out.append(_run_section(r, read_json(latency) if latency.exists() else None))
    out.append("## Changes after the freeze\n")
    late = [f"- {run_name(*r)}, {c['time']}: {', '.join(c['changed'])}" for r in done for c in changes(cfg, *r)]
    out.append("\n".join(late) + "\n" if late else "None.\n")
    out.append("## Reading the numbers\n")
    out.append("- AP is in points (0 to 100), mean over classes that have objects in the image set.\n"
               f"- Gain kept is undefined when the routed gain is under {cfg.metrics.min_denominator} AP50.\n"
               "- Intervals resample test images only. They do not cover training randomness; compare the two seeds of grouping 1.\n"
               "- Both found: images where at least one A and one B object are found at IoU 0.5, above each arm's cut-off from val.\n"
               "- The COCO AP change has no interval.\n")
    (folder / "report.md").write_text("\n".join(out))
    write_json(folder / "results.json", {"synthetic": cfg.synthetic, "decision": verdict, "runs": runs, "provenance": provenance(cfg)})
    log.info("decision: %s (%s). Report: %s", verdict["outcome"], verdict["why"], folder / "report.md")
