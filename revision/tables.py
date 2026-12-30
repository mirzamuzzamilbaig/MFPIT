"""LaTeX tables of the paper, written straight from the result files."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import NAMES   # noqa: E402

A = "mfpit_skip_"


def cell(runs, d=3):
    v = np.array(runs, float); m = f"{v.mean():.{d}f}"
    return m if len(v) == 1 else f"{m} $\\pm$ {v.std(ddof=1):.{d}f}"


def table(env, caption, label, spec, head, rows, note="", width=""):
    return "\n".join([f"\\begin{{{env}}}[!t]", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering", "\\resizebox{" + width + "\\linewidth}{!}{%", f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head + " \\\\", "\\midrule",
                      *[r if r == "\\midrule" else " & ".join(r) + " \\\\" for r in rows], "\\bottomrule", "\\end{tabular}%", "}", *([f"\\\\[2pt]\\parbox{{\\linewidth}}{{\\footnotesize {note}}}"] if note else []), f"\\end{{{env}}}", ""])


def main():
    a = argparse.ArgumentParser(); a.add_argument("--results", type=Path, required=True); a.add_argument("--out", type=Path, required=True); a = a.parse_args(); a.out.mkdir(exist_ok=True, parents=True)
    S, P, E = (json.load(open(a.results / f"{f}.json")) for f in ("summary", "physics_check", "errors"))
    b = lambda t: f"\\textbf{{{t}}}"; both = lambda r, k: np.mean([r[y][k][2] for y in ("2020", "2021")], 0)
    rows = []
    for i, (k, n) in enumerate(NAMES):
        if k not in S: continue
        r, f = S[k], S[k]["independent_2022"]; lo, hi = r["iou_block_ci_first_run"]
        if i == 4: rows.append("\\midrule")
        rows.append([n.replace("\n", " "), cell(r["2020"]["iou"][2]), cell(r["2021"]["iou"][2]), f"{lo:.2f}--{hi:.2f}", cell(r["change"]["2020"]["f1"][2], 2), cell(r["change"]["2021"]["f1"][2], 2), cell(both(r, "brier")), cell(both(r, "ece")), cell(f["water_or_flood_2022"]["iou"][2]), cell(f["new_flood_only"]["iou"][2])])
    head = " & ".join(["", "\\multicolumn{3}{c}{" + b("IoU, JRC labels") + "}", "\\multicolumn{2}{c}{" + b("Change F1") + "}", "\\multicolumn{2}{c}{" + b("Calibration, 2020--2021") + "}", "\\multicolumn{2}{c}{" + b("IoU, 2022 flood map") + "}"]) + " \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n" + " & ".join(b(x) for x in ("Method", "2020", "2021", "95\\% interval", "2020", "2021", "Brier", "ECE", "All water", "New flood"))
    (a.out / "tab_results.tex").write_text(table("table*", "Agreement With the Reference Maps on the Test Years and the 2022 Flood", "tab:results", "lccccccccc", head, rows,
        "Values with $\\pm$: mean and standard deviation of three training runs. The interval comes from resampling $64 \\times 64$ blocks of both test years (first run) and describes spatial variation only. Brier score and expected calibration error (ECE): lower is better."))
    rows = []
    for k, n in NAMES[7:]:
        if k not in S: continue
        r = S[k]; q = [v for m, v in sorted(P["runs"].items()) if m.rsplit("_s", 1)[0] == k]
        rows.append([n.replace("MFPIT, ", "").replace("\n", " ").capitalize(), cell(both(r, "iou")), cell(np.mean([r["change"][y]["f1"][2] for y in ("2020", "2021")], 0), 2), cell(r["independent_2022"]["water_or_flood_2022"]["iou"][2]), cell([v["storage_residual"] for v in q], 2), cell([v["map_area_residual"] for v in q], 2)])
    (a.out / "tab_physics.tex").write_text(table("table*", "Effect of the Water-Balance Terms in MFPIT With Identical Training", "tab:physics", "lccccc", " & ".join(b(x) for x in ("Physics term", "IoU", "Change F1", "IoU 2022", "Storage residual", "Map residual")), rows,
        "Mean $\\pm$ standard deviation of three runs. IoU and change F1 are averages of 2020 and 2021; IoU 2022 is for all water. Storage residual: mean $|\\hat{s}-\\tilde{b}|$. Map residual: the same for the standardized water area of the predicted map. The JRC maps themselves have a map residual of " + f"{P['assumption']['observed_area_residual_test']:.2f}.", "0.75"))
    keys = [k for k in ("last_year", "random_forest", "unet_-_none_lp0_lt0.0_b8", A + "none_lp0_lt0.1_b8") if k in E]; N = dict(NAMES)
    rows = [[n, f"{100 * E[keys[0]]['share_of_cells'][i]:.1f}", *[f"{100 * E[k]['error_rate'][i]:.1f}" for k in keys]] for i, n in enumerate(("Below 1\\%", "1--25\\%", "25--50\\%", "50--75\\%", "75--99\\%", "Above 99\\%"))] + ["\\midrule", ["All cells", "100.0", *[f"{100 * E[k]['overall']:.1f}" for k in keys]]]
    (a.out / "tab_errors.tex").write_text(table("table", "Error Rate (\\%) by Water Share of the Cell at 30\\,m, 2020--2021", "tab:errors", "lc" + "c" * len(keys), " & ".join(b(x) for x in ("Water share", "Cells (\\%)", *[N[k] for k in keys])), rows))


if __name__ == "__main__": main()
