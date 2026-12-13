"""Build the main REPORT.md (+ figures) from results/<emb>/results.json, compared with v0.

  python scripts/06_report_final.py results/openai-text-embedding-3-large
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAW_C, V0_C, FINAL_C, GREY = "#7a8599", "#9db8ea", "#2f6fdf", "#b8bec9"


def f4(x):
    return f"{x:.4f}"


def short(c):
    kind = {"residual": "residual", "full_linear": "full linear"}[c["kind"]]
    s = f"{kind}{' (symmetric)' if c['symmetric'] else ' (query-only)'}"
    if c["kind"] == "residual":
        s += f", r={c['rank']}, dropout={c['dropout']}"
    return (s + f", lr={c['lr']}, τ={c['temperature']}, wd={c['weight_decay']}, λ={c['stay_close']}, "
            f"n_pos={c['n_pos']}, noise={c['input_noise']}")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    root = Path(sys.argv[1])
    V0 = json.loads((root / "v0" / "results.json").read_text())
    R = json.loads((root / "results.json").read_text())
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    F = R["final"]
    raw = R["raw_test"]["ndcg@10"]
    v0_main = V0["main"]["test_ndcg@10_mean"]
    v0_best_name, v0_best = max(((k, v["test"]["ndcg@10"]) for k, v in V0["variants"].items()), key=lambda x: x[1])
    alpha = R["winner"]["alpha"]

    # headline
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = ["Raw 3-large", "v0 main\n(pre-registered)", "v0 best variant", "final single\n(mean of seeds)", "final ensemble"]
    vals = [raw, v0_main, v0_best, F["single_mean"], F["ensemble"]["ndcg@10"]]
    ax.bar(names, vals, color=[RAW_C, V0_C, V0_C, FINAL_C, FINAL_C])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.5, color="black", ls=":", lw=0.8)
    ax.set_ylim(0, max(0.55, max(vals) * 1.12))
    ax.set_ylabel("nDCG@10 (test)")
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figs / "headline.png")

    # overfitting: train vs dev curves, v0 main seed 0 vs final seed 0
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, hist, title in [(axes[0], V0["main"]["runs"][0]["history"], "v0 (main config)"),
                            (axes[1], F["runs"][0]["history"], "final (winner)")]:
        ep = [h["epoch"] for h in hist]
        ax.plot(ep, [h["train_ndcg@10"] for h in hist], color=GREY, marker=".", label="training queries")
        ax.plot(ep, [h["dev_ndcg@10"] for h in hist], color=FINAL_C, marker=".", label="dev queries")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("nDCG@10 (α=1)")
    axes[0].legend(frameon=False)
    save(fig, figs / "overfitting.png")

    # search: dev score by adapter type
    fig, ax = plt.subplots(figsize=(6, 3.3))
    kinds = [("residual", False), ("residual", True), ("full_linear", False), ("full_linear", True)]
    labels = ["residual\nquery-only", "residual\nsymmetric", "full linear\nquery-only", "full linear\nsymmetric"]
    for i, (k, s) in enumerate(kinds):
        ys = [r["dev_best"] for r in R["stage_a"] if r["config"]["kind"] == k and r["config"]["symmetric"] == s]
        ax.scatter(np.full(len(ys), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(ys)), ys, color=FINAL_C, s=18)
    ax.axhline(R["raw_dev"], color=RAW_C, ls="--", label="raw (dev)")
    ax.set_xticks(range(4), labels, fontsize=8)
    ax.set_ylabel("dev nDCG@10 (best α)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figs / "search.png")

    L = []
    w = L.append
    w("# Residual adapter on text-embedding-3-large: final results\n")
    w("Pure adapter only: no BM25, reranker, query expansion or other components. Same frozen "
      f"`{R['embedding_meta'].get('model')}` embeddings and the same NFCorpus splits as the first attempt (v0, see [v0/REPORT.md](v0/REPORT.md)).\n")
    w("![headline](figures/headline.png)\n")

    c = F["ensemble_vs_raw"]["ndcg@10"]
    cs = F["single_vs_raw_seed0"]["ndcg@10"]
    w("## Result (test, scored once)\n")
    w("| System | nDCG@10 | Δ vs raw | 95% CI | p |\n|---|---|---|---|---|")
    w(f"| Raw 3-large | {f4(raw)} | | | |")
    v0c = V0["main"]["vs_raw_seed0"]["ndcg@10"]
    w(f"| v0 main (pre-registered residual, query-only) | {f4(v0_main)} | {v0_main - raw:+.4f} | "
      f"seed 0: [{v0c['ci95'][0]:+.4f}, {v0c['ci95'][1]:+.4f}] | {v0c['wilcoxon_p']:.2g} |")
    w(f"| v0 best variant ({v0_best_name}) | {f4(v0_best)} | {v0_best - raw:+.4f} | | |")
    w(f"| **Final single model** (mean ± sd over {len(F['runs'])} seeds) | **{f4(F['single_mean'])}** ± {F['single_std']:.4f} | "
      f"{F['single_mean'] - raw:+.4f} | seed 0: [{cs['ci95'][0]:+.4f}, {cs['ci95'][1]:+.4f}] | {cs['wilcoxon_p']:.2g} |")
    w(f"| **Final ensemble** ({len(F['runs'])} adapters, outputs averaged) | **{f4(c['new_mean'])}** | {c['delta']:+.4f} "
      f"({c['relative_delta']:+.1%}) | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['wilcoxon_p']:.2g} |\n")
    w(f"Per query (ensemble): {c['wins']} better, {c['ties']} unchanged, {c['losses']} worse.\n")
    w("| Metric | Raw | Final ensemble | Δ | p |\n|---|---|---|---|---|")
    for m, cc in F["ensemble_vs_raw"].items():
        w(f"| {m} | {f4(cc['base_mean'])} | {f4(cc['new_mean'])} | {cc['delta']:+.4f} ({cc['relative_delta']:+.1%}) | {cc['wilcoxon_p']:.2g} |")
    w("")

    w("## Selected adapter\n")
    w(f"{short(R['winner']['config'])}; blend α = {alpha} "
      f"(q″ = normalize({alpha}·adapter(q) + {1 - alpha:.1f}·q)). {F['n_params']:,} parameters.\n")
    w("Selected by: random search on dev → top configs re-scored by 5-fold cross-validation over "
      "train+dev with fixed epochs → test scored once.\n")
    w("| Config (top by dev) | dev (α=1) | dev (best α) | 5-fold CV | CV raw | CV α |\n|---|---|---|---|---|---|")
    for r in sorted(R["stage_a"], key=lambda r: -r["dev_best"])[:len(R["stage_b"])]:
        b = R["stage_b"].get(r["key"])
        if b:
            w(f"| {short(r['config'])} | {f4(r['dev_alpha1'])} | {f4(r['dev_best'])} | **{f4(b['cv_best'])}** | "
              f"{f4(b['cv_raw'])} | {b['cv_best_alpha']} |")
    w(f"\n![search](figures/search.png)\n\n{len(R['stage_a'])} configurations searched; raw dev = {f4(R['raw_dev'])}.\n")

    w("## Overfitting\n")
    w("Score on training queries vs dev queries during training (α = 1).\n")
    w("![overfitting](figures/overfitting.png)\n")
    h1, h2 = V0["main"]["runs"][0]["history"], F["runs"][0]["history"]
    b1 = V0["main"]["runs"][0]["best_epoch"]
    b2 = F["runs"][0]["best_epoch"]
    w("| | Train (start → at best epoch) | Dev (start → best) | Gap at best epoch |\n|---|---|---|---|")
    for name, h, b in [("v0", h1, b1), ("final", h2, b2)]:
        w(f"| {name} | {h[0]['train_ndcg@10']:.3f} → {h[b]['train_ndcg@10']:.3f} | {h[0]['dev_ndcg@10']:.3f} → "
          f"{h[b]['dev_ndcg@10']:.3f} | {h[b]['train_ndcg@10'] - h[b]['dev_ndcg@10']:+.3f} |")
    w("")

    w("## Where it helps (ensemble vs raw)\n")
    for key, title in [("by_overlap", "Word overlap with relevant papers"), ("by_length", "Query length")]:
        w(f"**{title}**\n\n| Bucket | n | Raw | Final | Δ | % better | % worse |\n|---|---|---|---|---|---|---|")
        for r in R[key]:
            w(f"| {r['bucket']} | {r['n']} | {f4(r['raw'])} | {f4(r['adapter'])} | {r['delta']:+.4f} | "
              f"{r['win_rate']:.0%} | {r['loss_rate']:.0%} |")
        w("")

    w("## Data efficiency (single model)\n\n| Training queries | nDCG@10 |\n|---|---|")
    for r in R["data_efficiency"]:
        w(f"| {r['train_queries']} ({r['fraction']:.0%}) | {r['mean']:.4f} ± {r['std']:.4f} |")
    w(f"| raw | {f4(raw)} |\n")

    o = R["ood"]
    w("## Out-of-domain (SciFact)\n")
    w(f"Raw {f4(o['scifact_raw'])} → {f4(o['scifact_adapter'])} (Δ {o['vs_raw']['delta']:+.4f}, "
      f"CI [{o['vs_raw']['ci95'][0]:+.4f}, {o['vs_raw']['ci95'][1]:+.4f}], p={o['vs_raw']['wilcoxon_p']:.2g}); {o['note']}.\n")

    w("## Negative controls\n")
    sh = R["control_shuffled"]
    w(f"**Shuffled labels** (fixed {sh['fixed_epochs']} epochs):\n")
    w(f"| Seed | Fit on shuffled train labels | Test (α=1) | Test (α={alpha}) | Δ vs raw (α={alpha}) |\n|---|---|---|---|---|")
    for r in sh["runs"]:
        a = r[f"alpha_{alpha}"]
        w(f"| {r['seed']} | {r['train_start']:.3f} → {r['train_end']:.3f} | {f4(r['alpha_1.0']['test'])} | "
          f"{f4(a['test'])} | {a['vs_raw']['delta']:+.4f} |")
    rh = R["control_rhyme"]
    w(f"\n**Rhyme** (unseen rhyme groups at test):\n\n| | Train groups | Test (α=1) | Test (α={alpha}) |\n|---|---|---|---|")
    w(f"| Raw | {f4(rh['raw_train'])} | {f4(rh['raw_test'])} | {f4(rh['raw_test'])} |")
    for r in rh["runs"]:
        w(f"| Seed {r['seed']} | {f4(r['train_alpha1'])} | {f4(r['test_alpha1'])} | {f4(r['test_alpha'])} |")
    w("")

    lk = R["leakage"]["filtered_vs_raw"]
    w(f"## Leakage check\n\n{R['leakage']['flagged']} near-duplicate test queries removed: Δ {lk['delta']:+.4f} "
      f"(CI [{lk['ci95'][0]:+.4f}, {lk['ci95'][1]:+.4f}], p={lk['wilcoxon_p']:.2g}).\n")

    w("## Examples (ensemble)\n")
    for e in R["examples"]:
        w(f"**{e['kind']}: “{e['query']}”** ({e['n_relevant']} relevant): {e['raw_ndcg@10']:.2f} → {e['adapter_ndcg@10']:.2f}\n")
        w("| # | Raw | | Final | |\n|---|---|---|---|---|")
        for i, (a, b) in enumerate(zip(e["raw_top"], e["adapter_top"]), 1):
            g = lambda x: str(x["grade"]) if x["grade"] else "·"  # noqa: E731
            w(f"| {i} | {a['title'][:80]} | {g(a)} | {b['title'][:80]} | {g(b)} |")
        w("")
    (root / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"wrote {root / 'REPORT.md'}")


if __name__ == "__main__":
    main()
