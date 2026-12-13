"""v0 (first attempt): turn results/<name>/v0/results.json into REPORT.md plus figures.

  python scripts/04_report_v0.py results/openai-text-embedding-3-large/v0
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAW_C, AD_C, BM_C, GREY = "#7a8599", "#2f6fdf", "#c98a2b", "#b8bec9"


def f4(x):
    return f"{x:.4f}"


def pct(x):
    return f"{x:+.1%}"


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(R, fig_dir: Path):
    fig_dir.mkdir(exist_ok=True)
    b, m = R["baselines"], R["main"]

    # headline bars
    fig, ax = plt.subplots(figsize=(5, 3.2))
    names = ["BM25", "Raw 3-large", "+ residual adapter"]
    vals = [b["bm25"]["test"]["ndcg@10"], b["raw"]["test"]["ndcg@10"], m["test_ndcg@10_mean"]]
    errs = [0, 0, m["test_ndcg@10_std"]]
    ax.bar(names, vals, yerr=errs, color=[BM_C, RAW_C, AD_C], capsize=4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("nDCG@10 (test)")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, fig_dir / "headline.png")

    # per-query deltas
    d = np.array(R["per_query_deltas"])
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    lim = max(abs(d.min()), abs(d.max()), 1e-3)
    bins = np.linspace(-lim, lim, 41)
    ax.hist(d[d < 0], bins=bins, color=RAW_C, label=f"worse ({(d < -1e-12).sum()})")
    ax.hist(d[d > 0], bins=bins, color=AD_C, label=f"better ({(d > 1e-12).sum()})")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("per-query change in nDCG@10 (adapter − raw)")
    ax.set_ylabel("queries")
    ax.legend(frameon=False, title=f"unchanged: {(np.abs(d) <= 1e-12).sum()}")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, fig_dir / "per_query_deltas.png")

    # breakdowns
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, key, title in zip(axes, ["by_overlap", "by_length"],
                              ["by word overlap with relevant papers", "by query length"]):
        rows = R[key]
        x = np.arange(len(rows))
        ax.bar(x - 0.2, [r["raw"] for r in rows], 0.4, color=RAW_C, label="raw")
        ax.bar(x + 0.2, [r["adapter"] for r in rows], 0.4, color=AD_C, label="adapter")
        for i, r in enumerate(rows):
            ax.text(i + 0.2, r["adapter"] + 0.005, f"{r['delta']:+.3f}", ha="center", fontsize=8)
        ax.set_xticks(x, [f"{r['bucket']}\n(n={r['n']})" for r in rows], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("nDCG@10 (test)")
    axes[0].legend(frameon=False)
    save(fig, fig_dir / "breakdowns.png")

    # data efficiency
    de = R["data_efficiency"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    xs = [r["train_queries"] for r in de]
    ax.errorbar(xs, [r["test_ndcg@10_mean"] for r in de], yerr=[r["test_ndcg@10_std"] for r in de],
                color=AD_C, marker="o", capsize=3, label="adapter")
    ax.axhline(b["raw"]["test"]["ndcg@10"], color=RAW_C, ls="--", label="raw 3-large")
    ax.set_xscale("log")
    ax.set_xlabel("training queries")
    ax.set_ylabel("nDCG@10 (test)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, fig_dir / "data_efficiency.png")

    # dims
    dm = R["dims"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = np.arange(len(dm))
    ax.bar(x - 0.2, [r["raw"] for r in dm], 0.4, color=RAW_C, label="raw")
    ax.bar(x + 0.2, [r["adapter"] for r in dm], 0.4, color=AD_C, label="adapter")
    ax.set_xticks(x, [str(r["dims"]) for r in dm])
    ax.set_xlabel("embedding dimensions")
    ax.set_ylabel("nDCG@10 (test)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, fig_dir / "dims.png")

    # controls
    cs, cr = R["control_shuffled"], R["control_rhyme"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ax = axes[0]
    sh_test = np.mean([r["test"]["ndcg@10"] for r in cs["runs"]])
    ax.bar(["raw", "real labels", "shuffled labels"],
           [b["raw"]["test"]["ndcg@10"], m["test_ndcg@10_mean"], sh_test], color=[RAW_C, AD_C, GREY])
    ax.set_title("Shuffled-label control (NFCorpus test)", fontsize=10)
    ax.set_ylabel("nDCG@10")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    tr = np.mean([r["train"]["ndcg@10"] for r in cr["runs"]])
    te = np.mean([r["test"]["ndcg@10"] for r in cr["runs"]])
    x = np.arange(2)
    ax.bar(x - 0.2, [cr["raw_train"]["ndcg@10"], cr["raw_test"]["ndcg@10"]], 0.4, color=RAW_C, label="raw")
    ax.bar(x + 0.2, [tr, te], 0.4, color=AD_C, label="adapter")
    ax.set_xticks(x, ["seen rhyme groups\n(training)", "unseen rhyme groups\n(test)"])
    ax.set_title("Rhyme control: fits what it saw, can't generalize", fontsize=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, fig_dir / "controls.png")

    # stay-close tradeoff
    sw = R["ood"]["sweep"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    lams = [str(r["stay_close"]) for r in sw]
    ax.plot(lams, [r["nf_test"] - b["raw"]["test"]["ndcg@10"] for r in sw], marker="o", color=AD_C,
            label="NFCorpus (in-domain)")
    ax.plot(lams, [r["scifact"] - R["ood"]["scifact_raw_ndcg@10"] for r in sw], marker="s", color=BM_C,
            label="SciFact (out-of-domain)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("stay-close penalty λ")
    ax.set_ylabel("Δ nDCG@10 vs raw")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, fig_dir / "stay_close.png")


def criteria(R):
    c = R["main"]["vs_raw_seed0"]["ndcg@10"]
    c1 = c["delta"] > 0 and c["ci95"][0] > 0 and c["wilcoxon_p"] < 0.05
    sh = R["control_shuffled"]["runs"]
    c2 = all(r["vs_raw"]["ci95"][0] <= 0 for r in sh)
    rh = R["control_rhyme"]["runs"]
    c3 = all(r["vs_raw_test"]["ci95"][0] <= 0 or r["vs_raw_test"]["delta"] < 0.01 for r in rh)
    lam0 = R["ood"]["sweep"][0]
    drop = R["ood"]["scifact_raw_ndcg@10"] - lam0["scifact"]
    c4 = drop < 0.02
    ok = lambda b: "✅ met" if b else "❌ not met"  # noqa: E731
    return [
        ("Significant nDCG@10 gain over raw (CI excludes 0, p<0.05)", ok(c1),
         f"Δ {c['delta']:+.4f}, 95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], p={c['wilcoxon_p']:.2g}"),
        ("Shuffled-label control shows no gain", ok(c2),
         ", ".join(f"Δ {r['vs_raw']['delta']:+.4f}" for r in sh)),
        ("Rhyme control stays near raw on unseen groups", ok(c3),
         ", ".join(f"Δ {r['vs_raw_test']['delta']:+.4f}" for r in rh)),
        ("No substantial out-of-domain drop (<0.02 nDCG on SciFact, λ=0)", ok(c4),
         f"SciFact {R['ood']['scifact_raw_ndcg@10']:.4f} → {lam0['scifact']:.4f}"),
    ]


def report(R, out: Path):
    b, m = R["baselines"], R["main"]
    best = R["best_config"]
    L = []
    w = L.append
    w("# Residual adapter on OpenAI embeddings — NFCorpus results\n")
    w(f"Embeddings: `{R['embedding_meta'].get('model')}` ({R['data']['dim']} dims, "
      f"created {R['embedding_meta'].get('created')}). Profile: {R['profile']}. "
      f"Total runtime {R['total_seconds'] / 60:.1f} min.\n")
    w(f"Data: {R['data']['docs']} abstracts; {R['data']['train_queries']} train / "
      f"{R['data']['dev_queries']} dev / {R['data']['test_queries']} test queries; "
      f"{R['data']['test_mean_relevant']:.1f} relevant papers per test query on average.\n")
    w("![headline](figures/headline.png)\n")

    w("## Success criteria (fixed before running)\n")
    w("| Criterion | Result | Evidence |\n|---|---|---|")
    for a, r, e in criteria(R):
        w(f"| {a} | {r} | {e} |")
    w("")

    w("## Main result (test set)\n")
    w(f"Selected on dev: residual adapter, bottleneck r={best['rank']}, τ={best['temperature']}, "
      f"lr={best['lr']}, dropout={best['dropout']}. {m['n_params']:,} parameters. "
      f"Adapter numbers are seed 0; across {len(m['runs'])} seeds nDCG@10 = "
      f"{m['test_ndcg@10_mean']:.4f} ± {m['test_ndcg@10_std']:.4f}.\n")
    w("| Metric | BM25 | Raw 3-large | + Adapter | Δ vs raw | 95% CI | p (Wilcoxon) |")
    w("|---|---|---|---|---|---|---|")
    for k, c in m["vs_raw_seed0"].items():
        w(f"| {k} | {f4(b['bm25']['test'][k])} | {f4(c['base_mean'])} | **{f4(c['new_mean'])}** | "
          f"{c['delta']:+.4f} ({pct(c['relative_delta'])}) | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | "
          f"{c['wilcoxon_p']:.2g} |")
    c = m["vs_raw_seed0"]["ndcg@10"]
    w(f"\nPer query (nDCG@10): **{c['wins']} better, {c['ties']} unchanged, {c['losses']} worse** "
      f"out of {c['n']}.\n")
    w("![per-query deltas](figures/per_query_deltas.png)\n")

    w("## Adapter variants (test, mean over seeds; each tuned on dev)\n")
    w("| Variant | Params | nDCG@10 | ± | Δ vs raw (seed 0) | p |\n|---|---|---|---|---|---|")
    for name, v in R["variants"].items():
        c = v["vs_raw_seed0"]
        w(f"| {name} | {v['n_params']:,} | {f4(v['test']['ndcg@10'])} | {v['test_ndcg@10_std']:.4f} | "
          f"{c['delta']:+.4f} | {c['wilcoxon_p']:.2g} |")
    w("")

    w("## Where it helps\n")
    w("![breakdowns](figures/breakdowns.png)\n")
    for key, title in [("by_overlap", "Word overlap between query and its relevant papers"),
                       ("by_length", "Query length")]:
        w(f"**{title}**\n")
        w("| Bucket | n | Raw | Adapter | Δ | % better | % worse |\n|---|---|---|---|---|---|---|")
        for r in R[key]:
            w(f"| {r['bucket']} | {r['n']} | {f4(r['raw'])} | {f4(r['adapter'])} | {r['delta']:+.4f} | "
              f"{r['win_rate']:.0%} | {r['loss_rate']:.0%} |")
        w("")

    w("## Data efficiency\n")
    w("![data efficiency](figures/data_efficiency.png)\n")
    w("| Training queries | nDCG@10 (mean ± sd) |\n|---|---|")
    for r in R["data_efficiency"]:
        w(f"| {r['train_queries']} ({r['fraction']:.0%}) | {r['test_ndcg@10_mean']:.4f} ± {r['test_ndcg@10_std']:.4f} |")
    w(f"| raw (no training) | {f4(b['raw']['test']['ndcg@10'])} |\n")

    w("## Shorter vectors\n")
    w("Prefix-truncated and re-normalized vectors (how text-embedding-3 `dimensions` works).\n")
    w("![dims](figures/dims.png)\n")
    w("| Dims | Raw | Adapter |\n|---|---|---|")
    for r in R["dims"]:
        w(f"| {r['dims']} | {f4(r['raw'])} | {f4(r['adapter'])} |")
    w("")

    w("## Out-of-domain check (SciFact) and the stay-close penalty\n")
    w("The NFCorpus-trained query adapter applied unchanged to SciFact claims. λ penalizes how far the "
      "adapted query moves from the original.\n")
    w("![stay close](figures/stay_close.png)\n")
    w(f"| λ | NFCorpus test | SciFact (raw {f4(R['ood']['scifact_raw_ndcg@10'])}) | SciFact Δ | mean cos(q′, q) |")
    w("|---|---|---|---|---|")
    for r in R["ood"]["sweep"]:
        w(f"| {r['stay_close']} | {f4(r['nf_test'])} | {f4(r['scifact'])} | {r['scifact_vs_raw']['delta']:+.4f} | "
          f"{r['mean_cos_to_original_query']:.3f} |")
    w("")

    w("## Negative controls\n")
    w("![controls](figures/controls.png)\n")
    cs = R["control_shuffled"]
    w(f"**Shuffled labels.** Same pipeline and hyperparameters, queries paired with another query's papers, "
      f"trained a fixed {cs['fixed_epochs']} epochs (no early stopping on real labels).\n")
    w("| Seed | Fit on its (shuffled) training labels | Test nDCG@10 | Δ vs raw | 95% CI |\n|---|---|---|---|---|")
    for r in cs["runs"]:
        w(f"| {r['seed']} | {r['train_ndcg_start']:.4f} → {r['train_ndcg_end']:.4f} | {f4(r['test']['ndcg@10'])} | "
          f"{r['vs_raw']['delta']:+.4f} | [{r['vs_raw']['ci95'][0]:+.4f}, {r['vs_raw']['ci95'][1]:+.4f}] |")
    cr = R["control_rhyme"]
    w(f"\n**Rhyme (information not there).** {cr['vocab']} words; queries train/dev/test = "
      f"{cr['queries']['train']}/{cr['queries']['dev']}/{cr['queries']['test']}, split by rhyme group. "
      f"Positives rhyme but end in different letters. Chance recall@10 ≈ {cr['chance_recall@10']:.4f}. "
      f"Example test items: " + "; ".join(f"*{e['word']}* → {', '.join(e['rhymes'][:4])}" for e in cr["examples"][:3]) + "\n")
    w("| | Seen groups (train) nDCG@10 | Unseen groups (test) nDCG@10 | Test recall@10 |\n|---|---|---|---|")
    w(f"| Raw | {f4(cr['raw_train']['ndcg@10'])} | {f4(cr['raw_test']['ndcg@10'])} | {f4(cr['raw_test']['recall@10'])} |")
    for r in cr["runs"]:
        w(f"| Adapter seed {r['seed']} | {f4(r['train']['ndcg@10'])} | {f4(r['test']['ndcg@10'])} | {f4(r['test']['recall@10'])} |")
    w("")

    lk = R["leakage"]
    w("## Leakage check\n")
    w(f"{lk['exact_duplicates']} test queries are exact text duplicates of training queries; "
      f"{lk['near_duplicates_cos>=0.95']} have a training query with cosine ≥ 0.95 ({lk['flagged']} flagged in total). "
      f"Excluding them: Δ nDCG@10 = {lk['filtered_vs_raw']['delta']:+.4f} "
      f"(CI [{lk['filtered_vs_raw']['ci95'][0]:+.4f}, {lk['filtered_vs_raw']['ci95'][1]:+.4f}], "
      f"p={lk['filtered_vs_raw']['wilcoxon_p']:.2g}, n={lk['filtered_vs_raw']['n']}).\n")

    w("## Cost\n")
    w(f"- Parameters: {m['n_params']:,} (~{m['n_params'] * 4 / 1e6:.1f} MB float32)")
    w(f"- Training time (CPU, seed 0, incl. per-epoch dev evaluation): {m['runs'][0]['train_seconds']:.0f} s")
    w(f"- Added latency per query (CPU, batch of 1): {m['latency_us_per_query']:.0f} µs")
    w("- Corpus re-embedding needed: none (query-only adapter)\n")

    w("## Before / after examples\n")
    w("Grade: 2 = directly cited, 1 = indirectly relevant, · = not labeled relevant.\n")
    for e in R["examples"]:
        w(f"### {e['kind']}: “{e['query']}”\n")
        w(f"{e['n_relevant']} relevant papers. nDCG@10 {e['raw_ndcg@10']:.3f} → {e['adapter_ndcg@10']:.3f}\n")
        w("| # | Raw 3-large | | + Adapter | |\n|---|---|---|---|---|")
        for i, (a, c) in enumerate(zip(e["raw_top"], e["adapter_top"]), 1):
            g = lambda x: str(x["grade"]) if x["grade"] else "·"  # noqa: E731
            w(f"| {i} | {a['title'][:90]} | {g(a)} | {c['title'][:90]} | {g(c)} |")
        w("")
    w("## Limitations\n")
    w("- One dataset; relevance labels come from citations, so some 'wrong' results are actually relevant "
      "(this caps measurable gains and affects both systems equally).")
    w("- Test set has a few hundred queries; see confidence intervals.")
    w("- Research benchmark only; not validated for clinical use.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


def main():
    out = Path(sys.argv[1])
    R = json.loads((out / "results.json").read_text())
    make_figures(R, out / "figures")
    report(R, out)
    print(f"wrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
