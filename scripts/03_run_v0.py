"""v0 (first attempt): run every experiment and write results/<name>/v0/results.json.

  python scripts/03_run_v0.py                          # real OpenAI embeddings
  python scripts/03_run_v0.py --emb fake --quick      # fast pipeline smoke test

Selection discipline: every choice (hyperparameters, early-stopping epoch) uses the dev split.
The test split is only scored with already-selected configurations.
"""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapterlab import analysis  # noqa: E402
from adapterlab.bm25 import BM25Index  # noqa: E402
from adapterlab.data import load_beir  # noqa: E402
from adapterlab.embed import l2_normalize, load_embeddings, truncate_dims  # noqa: E402
from adapterlab.metrics import evaluate, mean_metrics  # noqa: E402
from adapterlab.models import build_adapter, n_params  # noqa: E402
from adapterlab.paths import EMB_ROOT, results_dir  # noqa: E402
from adapterlab.rhyme import build_rhyme_task, build_vocab, load_cmudict  # noqa: E402
from adapterlab.stats import paired_compare  # noqa: E402
from adapterlab.train import (EvalData, TrainConfig, TrainData, encode,  # noqa: E402
                              mine_hard_negatives, score, train_adapter)

PROFILES = {
    "full": dict(grid_rank=[64, 128, 256], grid_tau=[0.02, 0.05, 0.1], grid_lr=[1e-4, 3e-4, 1e-3],
                 main_seeds=5, variant_seeds=3, fractions=[0.1, 0.25, 0.5, 1.0], frac_seeds=3,
                 dims=[256, 1024], dim_seeds=3, stay_close=[0.0, 1.0, 5.0, 20.0],
                 shuffled_seeds=3, rhyme_seeds=3, rhyme_epochs=30, max_epochs=100),
    "quick": dict(grid_rank=[64], grid_tau=[0.05], grid_lr=[1e-3],
                  main_seeds=2, variant_seeds=1, fractions=[0.25, 1.0], frac_seeds=1,
                  dims=[256], dim_seeds=1, stay_close=[0.0, 5.0],
                  shuffled_seeds=1, rhyme_seeds=1, rhyme_epochs=3, max_epochs=4),
}

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_aligned(path, expected_ids=None):
    ids, X, meta = load_embeddings(path)
    if expected_ids is not None:
        pos = {q: i for i, q in enumerate(ids)}
        X = X[[pos[q] for q in expected_ids]]
        ids = list(expected_ids)
    return ids, l2_normalize(X), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="openai-text-embedding-3-large",
                    help="folder under data/embeddings")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    P = PROFILES["quick" if args.quick else "full"]
    emb = EMB_ROOT / args.emb
    out = Path(args.out) if args.out else results_dir(args.emb, args.quick) / "v0"
    (out / "models").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    R = {"profile": "quick" if args.quick else "full", "embeddings": args.emb}

    # ------------------------------------------------------------------ data
    nf = load_beir("nfcorpus")
    _, D, meta = load_aligned(emb / "nfcorpus_corpus.npz", nf.doc_ids)
    q_ids, Q_all, _ = load_embeddings(emb / "nfcorpus_queries.npz")
    Q_all = l2_normalize(Q_all)
    qpos = {q: i for i, q in enumerate(q_ids)}
    dim = D.shape[1]
    R["embedding_meta"] = meta

    def split(name):
        qids = nf.split_queries(name)
        rels = [nf.rel_indices(name, q) for q in qids]
        return qids, EvalData(Q_all[[qpos[q] for q in qids]], rels)

    tr_qids, tr_ev = split("train")
    dev_qids, dev = split("dev")
    te_qids, test = split("test")
    train = TrainData(tr_ev.Q, [np.array(sorted(r), dtype=np.int64) for r in tr_ev.rels],
                      [set(r) for r in tr_ev.rels])
    mine_hard_negatives(train, D)
    rng = np.random.default_rng(0)
    tr_probe = rng.choice(len(tr_qids), size=min(300, len(tr_qids)), replace=False)
    train_eval = EvalData(tr_ev.Q[tr_probe], [tr_ev.rels[i] for i in tr_probe])
    R["data"] = {"docs": len(nf.doc_ids), "dim": dim, "train_queries": len(tr_qids),
                 "dev_queries": len(dev_qids), "test_queries": len(te_qids),
                 "train_pairs": int(sum(len(p) for p in train.pos)),
                 "test_mean_relevant": float(np.mean([len(r) for r in test.rels]))}
    log(f"data: {R['data']}")

    def run(cfg, tr=train, dv=dev, D_=D, tev=None, verbose=False):
        cfg = replace(cfg, max_epochs=P["max_epochs"])
        return train_adapter(D_, tr, dv, cfg, train_eval=tev, verbose=verbose)

    def test_scores(res, ev=test, D_=D):
        return score(res.model, ev.Q, D_, res.config.symmetric)

    # ------------------------------------------------------------------ 1. baselines
    raw_test_s = test.Q @ D.T
    raw_test = evaluate(raw_test_s, test.rels)
    raw_dev = evaluate(dev.Q @ D.T, dev.rels)
    bm25 = BM25Index([nf.doc_text(i) for i in range(len(nf.doc_ids))])
    bm25_test = evaluate(bm25.scores([nf.queries[q] for q in te_qids]), test.rels)
    bm25_dev = evaluate(bm25.scores([nf.queries[q] for q in dev_qids]), dev.rels)
    R["baselines"] = {"raw": {"dev": mean_metrics(raw_dev), "test": mean_metrics(raw_test)},
                      "bm25": {"dev": mean_metrics(bm25_dev), "test": mean_metrics(bm25_test)}}
    untrained = build_adapter("residual", dim, 128, 0.1).eval()
    diff = float(np.abs(encode(untrained, test.Q) - test.Q).max())
    R["sanity_untrained_max_abs_diff"] = diff
    log(f"raw test ndcg@10 {R['baselines']['raw']['test']['ndcg@10']:.4f} | "
        f"bm25 {R['baselines']['bm25']['test']['ndcg@10']:.4f} | untrained diff {diff:.2e}")

    # ------------------------------------------------------------------ 2. hyperparameter grid (dev)
    def grid(base, ranks, taus, lrs, tag):
        rows, best = [], None
        for r in ranks:
            for tau in taus:
                for lr in lrs:
                    cfg = replace(base, rank=r, temperature=tau, lr=lr)
                    t = time.time()
                    res = run(cfg)
                    row = {"rank": r, "tau": tau, "lr": lr, "dev_ndcg@10": res.best_dev,
                           "best_epoch": res.best_epoch, "seconds": time.time() - t}
                    rows.append(row)
                    log(f"  grid[{tag}] r={r} tau={tau} lr={lr}: dev {res.best_dev:.4f} @ep{res.best_epoch}")
                    if best is None or res.best_dev > best[1]:
                        best = (cfg, res.best_dev)
        return rows, best[0]

    log("grid search: residual")
    grid_rows, best_cfg = grid(TrainConfig(kind="residual"), P["grid_rank"], P["grid_tau"],
                               P["grid_lr"], "residual")
    R["grid_residual"] = grid_rows
    R["best_config"] = asdict(best_cfg)
    log(f"best: {best_cfg.short()}")

    variant_cfgs = {"residual (query-only)": best_cfg}
    variant_grids = {}
    for name, base in [("linear residual (no GELU)", replace(best_cfg, kind="linear_residual")),
                       ("full linear (d x d)", replace(best_cfg, kind="full_linear")),
                       ("residual symmetric", replace(best_cfg, symmetric=True))]:
        log(f"grid search: {name}")
        rows, cfg = grid(base, [best_cfg.rank], P["grid_tau"], P["grid_lr"], name)
        variant_grids[name] = rows
        variant_cfgs[name] = cfg
    R["grid_variants"] = variant_grids

    # ------------------------------------------------------------------ 3. main result (test)
    log("main runs on test")
    main_runs, main_scores = [], []
    for seed in range(P["main_seeds"]):
        t = time.time()
        res = run(replace(best_cfg, seed=seed), tev=train_eval)
        secs = time.time() - t
        s = test_scores(res)
        pq = evaluate(s, test.rels)
        main_runs.append({"seed": seed, "train_seconds": secs, "best_epoch": res.best_epoch,
                          "dev_ndcg@10": res.best_dev, "test": mean_metrics(pq),
                          "history": res.history})
        main_scores.append((res, s, pq))
        log(f"  seed {seed}: test ndcg@10 {mean_metrics(pq)['ndcg@10']:.4f} ({secs:.1f}s)")
    res0, s0, pq0 = main_scores[0]
    torch.save(res0.model.state_dict(), out / "models" / "residual_seed0.pt")
    (out / "models" / "residual_seed0.json").write_text(json.dumps(asdict(res0.config), indent=2))
    seed_ndcg = np.array([r["test"]["ndcg@10"] for r in main_runs])
    avg_pq = {m: np.mean([x[2][m] for x in main_scores], axis=0) for m in pq0}
    R["main"] = {
        "runs": main_runs,
        "test_ndcg@10_mean": float(seed_ndcg.mean()), "test_ndcg@10_std": float(seed_ndcg.std()),
        "vs_raw_seed0": {m: paired_compare(raw_test[m], pq0[m]) for m in pq0},
        "vs_raw_seed_avg": {m: paired_compare(raw_test[m], avg_pq[m]) for m in pq0},
        "vs_bm25_seed0": paired_compare(bm25_test["ndcg@10"], pq0["ndcg@10"]),
        "n_params": n_params(res0.model),
    }
    # latency: one query at a time
    x = torch.from_numpy(test.Q[:1])
    with torch.no_grad():
        for _ in range(50):
            res0.model(x)
        t = time.perf_counter()
        for _ in range(1000):
            res0.model(x)
    R["main"]["latency_us_per_query"] = (time.perf_counter() - t) / 1000 * 1e6
    R["per_query_test_ndcg@10"] = {"qids": te_qids, "raw": raw_test["ndcg@10"].tolist(),
                                   "bm25": bm25_test["ndcg@10"].tolist(),
                                   "adapter_seed0": pq0["ndcg@10"].tolist()}
    c = R["main"]["vs_raw_seed0"]["ndcg@10"]
    log(f"main: raw {c['base_mean']:.4f} -> adapter {c['new_mean']:.4f} "
        f"(delta {c['delta']:+.4f}, CI {c['ci95'][0]:+.4f}..{c['ci95'][1]:+.4f}, p={c['wilcoxon_p']:.2g})")

    # variants on test
    R["variants"] = {}
    for name, cfg in variant_cfgs.items():
        vals, pqs = [], []
        for seed in range(P["variant_seeds"]):
            if name == "residual (query-only)" and seed < len(main_scores):
                pq = main_scores[seed][2]
                res = main_scores[seed][0]
            else:
                res = run(replace(cfg, seed=seed))
                pq = evaluate(test_scores(res), test.rels)
            vals.append(mean_metrics(pq))
            pqs.append(pq["ndcg@10"])
        R["variants"][name] = {
            "config": asdict(cfg), "n_params": n_params(res.model),
            "test": {m: float(np.mean([v[m] for v in vals])) for m in vals[0]},
            "test_ndcg@10_std": float(np.std([v["ndcg@10"] for v in vals])),
            "vs_raw_seed0": paired_compare(raw_test["ndcg@10"], pqs[0])}
        log(f"  variant {name}: test ndcg@10 {R['variants'][name]['test']['ndcg@10']:.4f}")

    # ------------------------------------------------------------------ 4. leakage check
    tr_text = {" ".join(nf.queries[q].lower().split()) for q in tr_qids}
    exact = np.array([" ".join(nf.queries[q].lower().split()) in tr_text for q in te_qids])
    near = (test.Q @ tr_ev.Q.T).max(axis=1) >= 0.95
    leak = exact | near
    keep = ~leak
    R["leakage"] = {"exact_duplicates": int(exact.sum()), "near_duplicates_cos>=0.95": int(near.sum()),
                    "flagged": int(leak.sum()),
                    "filtered_vs_raw": paired_compare(raw_test["ndcg@10"][keep], pq0["ndcg@10"][keep])}
    log(f"leakage: flagged {leak.sum()} test queries; filtered delta "
        f"{R['leakage']['filtered_vs_raw']['delta']:+.4f}")

    # ------------------------------------------------------------------ 5. where it helps
    base, new = raw_test["ndcg@10"], pq0["ndcg@10"]
    ov = np.array([analysis.lexical_overlap(nf.queries[q], [nf.doc_text(d) for d in test.rels[i]])
                   for i, q in enumerate(te_qids)])
    valid = ~np.isnan(ov)
    t1, t2 = np.percentile(ov[valid], [100 / 3, 200 / 3])
    ovf = np.where(valid, ov, -1.0)
    R["by_overlap"] = analysis.bucket_deltas(
        ovf, base, new, [0.0, t1, t2, 1.0001],
        [f"low overlap (<{t1:.2f})", f"mid ({t1:.2f}-{t2:.2f})", f"high (>={t2:.2f})"])
    qlen = np.array([len(nf.queries[q].split()) for q in te_qids], dtype=float)
    R["by_length"] = analysis.bucket_deltas(qlen, base, new, [1, 2, 4, 1000],
                                            ["1 word", "2-3 words", "4+ words"])
    R["per_query_deltas"] = (new - base).tolist()

    # ------------------------------------------------------------------ 6. data efficiency
    log("data efficiency")
    R["data_efficiency"] = []
    for frac in P["fractions"]:
        vals = []
        for seed in range(P["frac_seeds"]):
            if frac >= 1.0 and seed < len(main_runs):
                vals.append(main_runs[seed]["test"]["ndcg@10"])
                continue
            idx = np.random.default_rng(100 + seed).choice(len(tr_qids), int(len(tr_qids) * frac),
                                                          replace=False)
            res = run(replace(best_cfg, seed=seed), tr=train.subset(idx))
            vals.append(mean_metrics(evaluate(test_scores(res), test.rels))["ndcg@10"])
        R["data_efficiency"].append({"fraction": frac, "train_queries": int(len(tr_qids) * frac),
                                     "test_ndcg@10_mean": float(np.mean(vals)),
                                     "test_ndcg@10_std": float(np.std(vals))})
        log(f"  {frac:.0%}: {np.mean(vals):.4f}")

    # ------------------------------------------------------------------ 7. shorter vectors
    log("shorter vectors")
    R["dims"] = [{"dims": dim, "raw": R["baselines"]["raw"]["test"]["ndcg@10"],
                  "adapter": R["main"]["test_ndcg@10_mean"]}]
    for k in [k for k in P["dims"] if k < dim]:
        Dk = truncate_dims(D, k)
        trk = TrainData(truncate_dims(train.Q, k), train.pos, train.ignore)
        mine_hard_negatives(trk, Dk)
        devk = EvalData(truncate_dims(dev.Q, k), dev.rels)
        testk = EvalData(truncate_dims(test.Q, k), test.rels)
        raw_k = mean_metrics(evaluate(testk.Q @ Dk.T, test.rels))["ndcg@10"]
        vals = []
        for seed in range(P["dim_seeds"]):
            res = run(replace(best_cfg, seed=seed, rank=min(best_cfg.rank, k // 2)), tr=trk, dv=devk, D_=Dk)
            vals.append(mean_metrics(evaluate(test_scores(res, testk, Dk), test.rels))["ndcg@10"])
        R["dims"].append({"dims": k, "raw": raw_k, "adapter": float(np.mean(vals)),
                          "adapter_std": float(np.std(vals))})
        log(f"  {k} dims: raw {raw_k:.4f} adapter {np.mean(vals):.4f}")
    R["dims"].sort(key=lambda r: r["dims"])

    # ------------------------------------------------------------------ 8. out-of-domain (SciFact) + stay-close
    log("out-of-domain: SciFact, stay-close sweep")
    sf = load_beir("scifact")
    _, Dsf, _ = load_aligned(emb / "scifact_corpus.npz", sf.doc_ids)
    sf_q = sf.split_queries("test")
    _, Qsf, _ = load_aligned(emb / "scifact_queries.npz", sf_q)
    sf_rels = [sf.rel_indices("test", q) for q in sf_q]
    sf_raw = evaluate(Qsf @ Dsf.T, sf_rels)
    R["ood"] = {"scifact_raw_ndcg@10": mean_metrics(sf_raw)["ndcg@10"], "sweep": []}
    for lam in P["stay_close"]:
        res = run(replace(best_cfg, stay_close=lam, seed=0))
        nf_test = mean_metrics(evaluate(test_scores(res), test.rels))["ndcg@10"]
        sf_pq = evaluate(score(res.model, Qsf, Dsf), sf_rels)
        cosmove = float(np.mean(np.sum(encode(res.model, test.Q) * test.Q, axis=1)))
        R["ood"]["sweep"].append({
            "stay_close": lam, "nf_dev": res.best_dev, "nf_test": nf_test,
            "scifact": mean_metrics(sf_pq)["ndcg@10"],
            "scifact_vs_raw": paired_compare(sf_raw["ndcg@10"], sf_pq["ndcg@10"]),
            "mean_cos_to_original_query": cosmove})
        log(f"  lambda={lam}: NF test {nf_test:.4f} | SciFact {mean_metrics(sf_pq)['ndcg@10']:.4f} "
            f"(raw {R['ood']['scifact_raw_ndcg@10']:.4f}) | cos(q',e)={cosmove:.3f}")

    # ------------------------------------------------------------------ 9. negative control: shuffled labels
    log("control: shuffled labels")
    fixed = max(10, main_runs[0]["best_epoch"])
    R["control_shuffled"] = {"fixed_epochs": fixed, "runs": [],
                             "real_labels_train_ndcg": [main_runs[0]["history"][0].get("train_ndcg@10"),
                                                        max(h.get("train_ndcg@10", 0) for h in main_runs[0]["history"])]}
    for seed in range(P["shuffled_seeds"]):
        perm = np.random.default_rng(1000 + seed).permutation(len(tr_qids))
        sh = TrainData(train.Q, [train.pos[p] for p in perm], [train.ignore[p] for p in perm])
        mine_hard_negatives(sh, D)
        sh_eval = EvalData(train.Q[tr_probe], [{int(d): 1 for d in sh.pos[i]} for i in tr_probe])
        res = run(replace(best_cfg, seed=seed, fixed_epochs=fixed), tr=sh, tev=sh_eval)
        pq = evaluate(test_scores(res), test.rels)
        R["control_shuffled"]["runs"].append({
            "seed": seed, "test": mean_metrics(pq), "vs_raw": paired_compare(raw_test["ndcg@10"], pq["ndcg@10"]),
            "train_ndcg_start": res.history[0]["train_ndcg@10"], "train_ndcg_end": res.history[-1]["train_ndcg@10"],
            "history": res.history})
        log(f"  seed {seed}: test {mean_metrics(pq)['ndcg@10']:.4f} (raw {R['baselines']['raw']['test']['ndcg@10']:.4f}); "
            f"fit on shuffled train labels {res.history[0]['train_ndcg@10']:.4f}->{res.history[-1]['train_ndcg@10']:.4f}")

    # ------------------------------------------------------------------ 10. negative control: rhyme
    log("control: rhyme (information not there)")
    pron = load_cmudict()
    words = build_vocab([nf.doc_text(i) for i in range(len(nf.doc_ids))], pron)
    _, W, _ = load_aligned(emb / "rhyme_words.npz", words)
    task = build_rhyme_task(words, pron)

    def rhyme_ev(entries):
        return EvalData(W[[e["query_index"] for e in entries]], [{p: 1 for p in e["pos"]} for e in entries],
                        [e["ignore"] - set(e["pos"]) for e in entries])

    sp = task["splits"]
    rtrain = TrainData(W[[e["query_index"] for e in sp["train"]]],
                       [np.array(e["pos"], dtype=np.int64) for e in sp["train"]],
                       [e["ignore"] for e in sp["train"]])
    mine_hard_negatives(rtrain, W)
    rdev, rtest = rhyme_ev(sp["dev"]), rhyme_ev(sp["test"])
    probe = np.random.default_rng(0).choice(len(sp["train"]), size=min(300, len(sp["train"])), replace=False)
    rtrain_eval = rhyme_ev([sp["train"][i] for i in probe])
    r_raw_test = evaluate(rtest.Q @ W.T, rtest.rels, rtest.exclude)
    r_raw_train = evaluate(rtrain_eval.Q @ W.T, rtrain_eval.rels, rtrain_eval.exclude)
    R["control_rhyme"] = {"vocab": len(words), "queries": {k: len(v) for k, v in sp.items()},
                          "groups": task["n_groups"], "epochs": P["rhyme_epochs"],
                          "raw_test": mean_metrics(r_raw_test), "raw_train": mean_metrics(r_raw_train),
                          "chance_recall@10": float(np.mean([10 * len(r) / len(words) for r in rtest.rels])),
                          "runs": []}
    for seed in range(P["rhyme_seeds"]):
        res = train_adapter(W, rtrain, rdev, replace(best_cfg, seed=seed, fixed_epochs=P["rhyme_epochs"]),
                            train_eval=rtrain_eval)
        pt = evaluate(score(res.model, rtest.Q, W), rtest.rels, rtest.exclude)
        ptr = evaluate(score(res.model, rtrain_eval.Q, W), rtrain_eval.rels, rtrain_eval.exclude)
        R["control_rhyme"]["runs"].append({"seed": seed, "test": mean_metrics(pt), "train": mean_metrics(ptr),
                                           "vs_raw_test": paired_compare(r_raw_test["ndcg@10"], pt["ndcg@10"]),
                                           "history": res.history})
        log(f"  seed {seed}: train {mean_metrics(r_raw_train)['ndcg@10']:.4f}->{mean_metrics(ptr)['ndcg@10']:.4f} | "
            f"test {mean_metrics(r_raw_test)['ndcg@10']:.4f}->{mean_metrics(pt)['ndcg@10']:.4f}")
    rr = sp["test"][:5]
    R["control_rhyme"]["examples"] = [{"word": e["word"], "rhymes": [words[p] for p in e["pos"]][:8]} for e in rr]

    # ------------------------------------------------------------------ 11. qualitative examples
    d = new - base
    order = np.argsort(d)
    picks = list(order[::-1][:4]) + list(order[:2])
    others = [i for i in np.random.default_rng(7).permutation(len(d)) if i not in picks]
    picks += others[:4]
    R["examples"] = analysis.examples(te_qids, nf.queries, test.rels, raw_test_s, s0, base, new,
                                      nf.doc_titles, [int(i) for i in picks])
    for e, kind in zip(R["examples"], ["top gain"] * 4 + ["top loss"] * 2 + ["random"] * 4):
        e["kind"] = kind

    R["total_seconds"] = time.time() - T0
    (out / "results.json").write_text(json.dumps(R, indent=1, default=float))
    log(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
