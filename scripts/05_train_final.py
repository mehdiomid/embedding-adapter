"""Final model: train the adapter better (pure adapter, no other components).

Changes vs v0 (03_run_v0.py):
  * multi-positive InfoNCE (n_pos relevant papers per query per step)
  * regularization searched, not fixed: stay-close penalty, input noise, weight decay, dropout, low lr
  * blend alpha: q'' = normalize(a * adapter(q) + (1 - a) * q)  (still a single adapter)
  * adapter type searched: residual / full linear, query-only / symmetric
  * output-averaged 5-seed ensemble reported alongside single models

Selection protocol (test is never used until stage C):
  A. random search, each config trained on train with early stopping on dev; alpha picked on dev
  B. top-K configs re-scored by 5-fold cross-validation over train+dev queries, with a FIXED epoch
     count (stage A's best epoch), so held-out folds are never used for early stopping;
     alpha picked by mean CV score
  C. winner retrained on train (early stopping on dev), 5 seeds, scored once on test
  D. controls, out-of-domain, breakdowns, data efficiency for the winner

  python scripts/05_train_final.py                 # ~3-4 h on a laptop CPU, resumable
  python scripts/05_train_final.py --emb fake --quick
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
from adapterlab.data import load_beir  # noqa: E402
from adapterlab.embed import l2_normalize, load_embeddings  # noqa: E402
from adapterlab.metrics import evaluate, mean_metrics  # noqa: E402
from adapterlab.models import n_params  # noqa: E402
from adapterlab.paths import EMB_ROOT, results_dir  # noqa: E402
from adapterlab.rhyme import build_rhyme_task, build_vocab, load_cmudict  # noqa: E402
from adapterlab.stats import paired_compare  # noqa: E402
from adapterlab.train import (EvalData, TrainConfig, TrainData, blended_scores,  # noqa: E402
                              encode, mine_hard_negatives, train_adapter)

ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
KINDS = [("residual", False), ("residual", True), ("full_linear", False), ("full_linear", True)]
SPACE = dict(rank=[128, 256, 512], lr=[2e-5, 5e-5, 1e-4, 2e-4], temperature=[0.02, 0.03, 0.05],
             weight_decay=[0.01, 0.1, 0.5], dropout=[0.1, 0.3], stay_close=[0.0, 0.5, 1.0, 2.0, 5.0],
             n_pos=[1, 4, 8, 16], input_noise=[0.0, 0.05, 0.1, 0.2])
PROFILES = {
    "full": dict(per_kind=10, top_k=4, folds=5, seeds=5, ctrl_seeds=3, frac_seeds=3,
                 fractions=[0.1, 0.25, 0.5], max_epochs=60, patience=5, rhyme_epochs=30),
    "quick": dict(per_kind=1, top_k=2, folds=2, seeds=2, ctrl_seeds=1, frac_seeds=1,
                  fractions=[0.25], max_epochs=3, patience=2, rhyme_epochs=3),
}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sample_configs(per_kind, seed=0):
    rng = np.random.default_rng(seed)
    cfgs = []
    for kind, sym in KINDS:
        for _ in range(per_kind):
            c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
            c = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in c.items()}
            cfgs.append(TrainConfig(kind=kind, symmetric=sym, **c))
    return cfgs


def encodings(res, Q, D):
    """Adapter outputs for queries (and docs if symmetric)."""
    Qa = encode(res.model, Q)
    Da = encode(res.model, D) if res.config.symmetric else None
    return Qa, Da


def alpha_curve(Qa, Q, Da, D, rels, metric="ndcg@10"):
    return {a: mean_metrics(evaluate(blended_scores(Qa, Q, Da, D, a), rels))[metric] for a in ALPHAS}


def cfg_key(cfg):
    d = asdict(cfg)
    d.pop("seed")
    d.pop("max_epochs")
    d.pop("patience")
    d.pop("fixed_epochs")
    return json.dumps(d, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="openai-text-embedding-3-large")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    P = PROFILES["quick" if args.quick else "full"]
    emb = EMB_ROOT / args.emb
    out = results_dir(args.emb, args.quick)
    (out / "models").mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    S = json.loads(state_path.read_text()) if state_path.exists() else {}

    def checkpoint():
        state_path.write_text(json.dumps(S, indent=1, default=float))

    # ------------------------------------------------------------------ data
    nf = load_beir("nfcorpus")
    ids, D, meta = load_embeddings(emb / "nfcorpus_corpus.npz")
    assert ids == nf.doc_ids
    D = l2_normalize(D)
    q_ids, Q_all, _ = load_embeddings(emb / "nfcorpus_queries.npz")
    Q_all = l2_normalize(Q_all)
    qpos = {q: i for i, q in enumerate(q_ids)}

    def split(name):
        qids = nf.split_queries(name)
        return qids, EvalData(Q_all[[qpos[q] for q in qids]], [nf.rel_indices(name, q) for q in qids])

    tr_qids, tr_ev = split("train")
    dev_qids, dev = split("dev")
    te_qids, test = split("test")

    def make_train(ev):
        td = TrainData(ev.Q, [np.array(sorted(r), dtype=np.int64) for r in ev.rels], [set(r) for r in ev.rels])
        return mine_hard_negatives(td, D)

    train = make_train(tr_ev)
    probe = np.random.default_rng(0).choice(len(tr_qids), size=min(300, len(tr_qids)), replace=False)
    train_probe = EvalData(tr_ev.Q[probe], [tr_ev.rels[i] for i in probe])
    raw_test = evaluate(test.Q @ D.T, test.rels)
    raw_dev = mean_metrics(evaluate(dev.Q @ D.T, dev.rels))["ndcg@10"]
    log(f"raw dev {raw_dev:.4f} | raw test {raw_test['ndcg@10'].mean():.4f}")

    def fit(cfg, tr=train, dv=dev, tev=None):
        cfg = replace(cfg, max_epochs=P["max_epochs"], patience=P["patience"])
        return train_adapter(D, tr, dv, cfg, train_eval=tev)

    # ------------------------------------------------------------------ A. random search (dev)
    cfgs = sample_configs(P["per_kind"])
    S.setdefault("stage_a", [])
    done = {r["key"] for r in S["stage_a"]}
    log(f"stage A: {len(cfgs)} configs ({len(done)} already done)")
    for i, cfg in enumerate(cfgs):
        key = cfg_key(cfg)
        if key in done:
            continue
        t = time.time()
        res = fit(cfg)
        Qa, Da = encodings(res, dev.Q, D)
        curve = alpha_curve(Qa, dev.Q, Da, D, dev.rels)
        best_a = max(curve, key=curve.get)
        S["stage_a"].append({"key": key, "config": asdict(cfg), "best_epoch": res.best_epoch,
                             "dev_alpha1": curve[1.0], "dev_best": curve[best_a], "best_alpha": best_a,
                             "seconds": time.time() - t})
        checkpoint()
        log(f"  A[{i + 1}/{len(cfgs)}] {cfg.short()} -> dev {curve[1.0]:.4f} (alpha {best_a}: "
            f"{curve[best_a]:.4f}) ep{res.best_epoch} {time.time() - t:.0f}s")

    ranked = sorted(S["stage_a"], key=lambda r: -r["dev_best"])
    top = ranked[:P["top_k"]]

    # ------------------------------------------------------------------ B. 5-fold CV over train+dev
    all_qids = tr_qids + dev_qids
    all_Q = np.concatenate([tr_ev.Q, dev.Q])
    all_rels = tr_ev.rels + dev.rels
    pool = make_train(EvalData(all_Q, all_rels))
    folds = np.array_split(np.random.default_rng(42).permutation(len(all_qids)), P["folds"])
    S.setdefault("stage_b", {})
    log(f"stage B: {len(top)} configs x {P['folds']} folds")
    for r in top:
        if r["key"] in S["stage_b"]:
            continue
        cfg = TrainConfig(**{**r["config"], "fixed_epochs": max(1, r["best_epoch"])})
        per_fold = []
        for k, held in enumerate(folds):
            tr_idx = np.setdiff1d(np.arange(len(all_qids)), held)
            held_ev = EvalData(all_Q[held], [all_rels[j] for j in held])
            res = fit(cfg, tr=pool.subset(tr_idx), dv=held_ev)
            Qa, Da = encodings(res, held_ev.Q, D)
            raw_fold = mean_metrics(evaluate(held_ev.Q @ D.T, held_ev.rels))["ndcg@10"]
            per_fold.append({"raw": raw_fold, "curve": alpha_curve(Qa, held_ev.Q, Da, D, held_ev.rels)})
            log(f"  B {TrainConfig(**r['config']).short()} fold {k}: raw {raw_fold:.4f} "
                f"adapter {per_fold[-1]['curve'][1.0]:.4f}")
        mean_curve = {a: float(np.mean([f["curve"][a] for f in per_fold])) for a in ALPHAS}
        best_a = max(mean_curve, key=mean_curve.get)
        S["stage_b"][r["key"]] = {
            "config": r["config"], "epochs": cfg.fixed_epochs, "cv_curve": mean_curve,
            "cv_best_alpha": best_a, "cv_best": mean_curve[best_a],
            "cv_raw": float(np.mean([f["raw"] for f in per_fold])),
            "cv_fold_deltas": [f["curve"][best_a] - f["raw"] for f in per_fold]}
        checkpoint()
        log(f"  B result: CV {mean_curve[best_a]:.4f} @alpha {best_a} (raw {S['stage_b'][r['key']]['cv_raw']:.4f})")

    winner_key = max((r["key"] for r in top), key=lambda k: S["stage_b"][k]["cv_best"])
    W = S["stage_b"][winner_key]
    best_cfg = TrainConfig(**W["config"])
    alpha = W["cv_best_alpha"]
    log(f"winner: {best_cfg.short()} alpha={alpha}")

    # ------------------------------------------------------------------ C. final: test once
    R = {"profile": "quick" if args.quick else "full", "embeddings": args.emb, "embedding_meta": meta,
         "search_space": SPACE, "alphas": ALPHAS, "stage_a": S["stage_a"], "stage_b": S["stage_b"],
         "winner": {"config": asdict(best_cfg), "alpha": alpha}, "raw_dev": raw_dev,
         "raw_test": mean_metrics(raw_test)}
    runs, Qas, Das, pqs = [], [], [], []
    for seed in range(P["seeds"]):
        t = time.time()
        res = fit(replace(best_cfg, seed=seed), tev=train_probe)
        secs = time.time() - t
        Qa, Da = encodings(res, test.Q, D)
        pq = evaluate(blended_scores(Qa, test.Q, Da, D, alpha), test.rels)
        pq1 = evaluate(blended_scores(Qa, test.Q, Da, D, 1.0), test.rels)
        runs.append({"seed": seed, "best_epoch": res.best_epoch, "train_seconds": secs,
                     "test": mean_metrics(pq), "test_alpha1": mean_metrics(pq1), "history": res.history})
        Qas.append(Qa)
        Das.append(Da)
        pqs.append(pq)
        torch.save(res.model.state_dict(), out / "models" / f"winner_seed{seed}.pt")
        log(f"  C seed {seed}: test {mean_metrics(pq)['ndcg@10']:.4f} (alpha=1: "
            f"{mean_metrics(pq1)['ndcg@10']:.4f}) ep{res.best_epoch} {secs:.0f}s")
        last_model = res.model
    (out / "models" / "winner.json").write_text(json.dumps({"config": asdict(best_cfg), "alpha": alpha}, indent=2))
    Qe = np.mean(Qas, axis=0)
    De = None if Das[0] is None else np.mean(Das, axis=0)
    ens_scores = blended_scores(Qe, test.Q, De, D, alpha)
    ens = evaluate(ens_scores, test.rels)
    single = np.array([r["test"]["ndcg@10"] for r in runs])
    R["final"] = {
        "runs": runs, "n_params": n_params(last_model),
        "single_mean": float(single.mean()), "single_std": float(single.std()),
        "single_vs_raw_seed0": {m: paired_compare(raw_test[m], pqs[0][m]) for m in raw_test},
        "ensemble": mean_metrics(ens),
        "ensemble_vs_raw": {m: paired_compare(raw_test[m], ens[m]) for m in raw_test},
    }
    c = R["final"]["ensemble_vs_raw"]["ndcg@10"]
    log(f"final: single {single.mean():.4f}±{single.std():.4f} | ensemble {c['new_mean']:.4f} "
        f"(delta {c['delta']:+.4f}, CI {c['ci95'][0]:+.4f}..{c['ci95'][1]:+.4f}, p={c['wilcoxon_p']:.2g})")

    # ------------------------------------------------------------------ D. analyses on the ensemble
    base, new = raw_test["ndcg@10"], ens["ndcg@10"]
    tr_text = {" ".join(nf.queries[q].lower().split()) for q in tr_qids}
    leak = np.array([" ".join(nf.queries[q].lower().split()) in tr_text for q in te_qids]) | \
        ((test.Q @ tr_ev.Q.T).max(axis=1) >= 0.95)
    R["leakage"] = {"flagged": int(leak.sum()), "filtered_vs_raw": paired_compare(base[~leak], new[~leak])}
    ov = np.array([analysis.lexical_overlap(nf.queries[q], [nf.doc_text(d) for d in test.rels[i]])
                   for i, q in enumerate(te_qids)])
    valid = ~np.isnan(ov)
    t1, t2 = np.percentile(ov[valid], [100 / 3, 200 / 3])
    R["by_overlap"] = analysis.bucket_deltas(np.where(valid, ov, -1.0), base, new, [0.0, t1, t2, 1.0001],
                                             [f"low (<{t1:.2f})", f"mid ({t1:.2f}-{t2:.2f})", f"high (>={t2:.2f})"])
    qlen = np.array([len(nf.queries[q].split()) for q in te_qids], dtype=float)
    R["by_length"] = analysis.bucket_deltas(qlen, base, new, [1, 2, 4, 1000], ["1 word", "2-3 words", "4+ words"])
    R["per_query_deltas"] = (new - base).tolist()
    d = new - base
    order = np.argsort(d)
    picks = [int(i) for i in list(order[::-1][:4]) + list(order[:2])]
    R["examples"] = analysis.examples(te_qids, nf.queries, test.rels, test.Q @ D.T, ens_scores, base, new,
                                      nf.doc_titles, picks)
    for e, kind in zip(R["examples"], ["top gain"] * 4 + ["top loss"] * 2):
        e["kind"] = kind

    # out-of-domain: SciFact (symmetric adapters also transform SciFact docs)
    sf = load_beir("scifact")
    sids, Dsf, _ = load_embeddings(emb / "scifact_corpus.npz")
    assert sids == sf.doc_ids
    Dsf = l2_normalize(Dsf)
    sq_ids, Qsf, _ = load_embeddings(emb / "scifact_queries.npz")
    Qsf = l2_normalize(Qsf)
    sf_rels = [sf.rel_indices("test", q) for q in sq_ids]
    sf_raw = evaluate(Qsf @ Dsf.T, sf_rels)
    Qsa = encode(last_model, Qsf)
    Dsa = encode(last_model, Dsf) if best_cfg.symmetric else None
    sf_new = evaluate(blended_scores(Qsa, Qsf, Dsa, Dsf, alpha), sf_rels)
    R["ood"] = {"scifact_raw": mean_metrics(sf_raw)["ndcg@10"], "scifact_adapter": mean_metrics(sf_new)["ndcg@10"],
                "vs_raw": paired_compare(sf_raw["ndcg@10"], sf_new["ndcg@10"]),
                "note": f"single model, seed {P['seeds'] - 1}, alpha {alpha}"}
    log(f"SciFact: raw {R['ood']['scifact_raw']:.4f} -> {R['ood']['scifact_adapter']:.4f}")

    # data efficiency
    R["data_efficiency"] = []
    for frac in P["fractions"]:
        vals = []
        for seed in range(P["frac_seeds"]):
            idx = np.random.default_rng(100 + seed).choice(len(tr_qids), int(len(tr_qids) * frac), replace=False)
            res = fit(replace(best_cfg, seed=seed), tr=train.subset(idx))
            Qa, Da = encodings(res, test.Q, D)
            vals.append(mean_metrics(evaluate(blended_scores(Qa, test.Q, Da, D, alpha), test.rels))["ndcg@10"])
        R["data_efficiency"].append({"fraction": frac, "train_queries": int(len(tr_qids) * frac),
                                     "mean": float(np.mean(vals)), "std": float(np.std(vals))})
        log(f"  data {frac:.0%}: {np.mean(vals):.4f}")
    R["data_efficiency"].append({"fraction": 1.0, "train_queries": len(tr_qids),
                                 "mean": float(single.mean()), "std": float(single.std())})

    # control: shuffled labels
    fixed = max(10, runs[0]["best_epoch"])
    R["control_shuffled"] = {"fixed_epochs": fixed, "runs": []}
    for seed in range(P["ctrl_seeds"]):
        perm = np.random.default_rng(1000 + seed).permutation(len(tr_qids))
        sh = mine_hard_negatives(TrainData(train.Q, [train.pos[p] for p in perm],
                                           [train.ignore[p] for p in perm]), D)
        sh_probe = EvalData(train.Q[probe], [{int(x): 1 for x in sh.pos[i]} for i in probe])
        res = fit(replace(best_cfg, seed=seed, fixed_epochs=fixed), tr=sh, tev=sh_probe)
        Qa, Da = encodings(res, test.Q, D)
        out_r = {"seed": seed, "train_start": res.history[0]["train_ndcg@10"],
                 "train_end": res.history[-1]["train_ndcg@10"]}
        for a in (1.0, alpha):
            pq = evaluate(blended_scores(Qa, test.Q, Da, D, a), test.rels)
            out_r[f"alpha_{a}"] = {"test": mean_metrics(pq)["ndcg@10"],
                                   "vs_raw": paired_compare(base, pq["ndcg@10"])}
        R["control_shuffled"]["runs"].append(out_r)
        log(f"  shuffled seed {seed}: test {out_r[f'alpha_{alpha}']['test']:.4f} (alpha={alpha}), "
            f"{out_r['alpha_1.0']['test']:.4f} (alpha=1); fit {out_r['train_start']:.3f}->{out_r['train_end']:.3f}")

    # control: rhyme
    pron = load_cmudict()
    words = build_vocab([nf.doc_text(i) for i in range(len(nf.doc_ids))], pron)
    wids, W, _ = load_embeddings(emb / "rhyme_words.npz")
    assert wids == words
    W = l2_normalize(W)
    sp = build_rhyme_task(words, pron)["splits"]

    def rev(entries):
        return EvalData(W[[e["query_index"] for e in entries]], [{p: 1 for p in e["pos"]} for e in entries],
                        [e["ignore"] - set(e["pos"]) for e in entries])

    rtrain = mine_hard_negatives(TrainData(W[[e["query_index"] for e in sp["train"]]],
                                           [np.array(e["pos"], dtype=np.int64) for e in sp["train"]],
                                           [e["ignore"] for e in sp["train"]]), W)
    rdev, rtest = rev(sp["dev"]), rev(sp["test"])
    rprobe = rev([sp["train"][i] for i in
                  np.random.default_rng(0).choice(len(sp["train"]), min(300, len(sp["train"])), replace=False)])

    def rscore(model, ev, a):
        Qa = encode(model, ev.Q)
        Da = encode(model, W) if best_cfg.symmetric else None
        return mean_metrics(evaluate(blended_scores(Qa, ev.Q, Da, W, a), ev.rels, ev.exclude))["ndcg@10"]

    R["control_rhyme"] = {"raw_train": mean_metrics(evaluate(rprobe.Q @ W.T, rprobe.rels, rprobe.exclude))["ndcg@10"],
                          "raw_test": mean_metrics(evaluate(rtest.Q @ W.T, rtest.rels, rtest.exclude))["ndcg@10"],
                          "runs": []}
    for seed in range(P["ctrl_seeds"]):
        cfg = replace(best_cfg, seed=seed, fixed_epochs=P["rhyme_epochs"], max_epochs=P["max_epochs"])
        res = train_adapter(W, rtrain, rdev, cfg)
        test_scores_r = {a: rscore(res.model, rtest, a) for a in (1.0, alpha)}
        R["control_rhyme"]["runs"].append({"seed": seed, "train_alpha1": rscore(res.model, rprobe, 1.0),
                                           "test_alpha1": test_scores_r[1.0], "test_alpha": test_scores_r[alpha]})
        log(f"  rhyme seed {seed}: train {R['control_rhyme']['raw_train']:.4f}->"
            f"{R['control_rhyme']['runs'][-1]['train_alpha1']:.4f} | test {R['control_rhyme']['raw_test']:.4f}->"
            f"{test_scores_r[1.0]:.4f} (alpha=1), {test_scores_r[alpha]:.4f} (alpha={alpha})")

    R["total_seconds_this_session"] = time.time() - T0
    (out / "results.json").write_text(json.dumps(R, indent=1, default=float))
    log(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
