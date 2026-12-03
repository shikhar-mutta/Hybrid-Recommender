"""Two further checks  (run from the project root).

A. Which ITEMS does the hybrid win on?
   Expectation (written before the warm-film breakdown was first run): the hybrid finds more
   of the hidden liked films than either representation alone for films with few training
   ratings, and not for popular films.  (The result for films with NO ratings, the cold-start
   experiment, was already known; here it only gets paired intervals.)

B. How much do tags matter?  The film text uses all tags.  Warm splits: drop every tag that a
   user attached to a film whose rating by that user is hidden.  Cold start: drop ALL tags of
   the cold films (title and genres only, like a film nobody has seen).  Films are re-embedded;
   hyper-parameters are kept as tuned.

Also: paired intervals for the hybrid against every method over all users.

Writes results/extra_checks.json.
"""
import os, sys, json, pickle
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "build")]
import numpy as np, pandas as pd
import hybrid_rec as H
from activity_groups import SEEDS, K, NBOOT, HYB, ICF, CONTENT, WALK, METHODS, score, per_user, interval, verdict

BINS = [("0", 0, 0), ("1-9", 1, 9), ("10-49", 10, 49), ("50+", 50, 10**9)]   # training ratings of the hidden film
COLD_METHODS = ["Random", ICF, WALK, CONTENT, HYB]


def paired(a, b, rng):
    """Mean of a-b over users, with a 95 % bootstrap interval."""
    d = a - b
    d = d[np.isfinite(d)]
    return {"mean": float(d.mean()), "ci": interval(d[rng.integers(0, len(d), (NBOOT, len(d)))].mean(1))}


def user_mean(x):
    """users x splits -> one value per user (NaN if never evaluable)."""
    x = np.array(x)
    n = np.isfinite(x).sum(0)
    return np.where(n > 0, np.nansum(x, 0) / np.maximum(n, 1), np.nan)


def bin_recall(S, ctx, seed=0):
    """Per film-popularity bin: each user's share of hidden liked films of that bin found in the top K."""
    top = H.top_k(S, ctx, K, None, np.random.default_rng(seed))
    got = np.zeros_like(ctx.rel)
    got[np.arange(ctx.nU)[:, None], top] = True
    out = {}
    for name, lo, hi in BINS:
        rel = ctx.rel & ((ctx.pop >= lo) & (ctx.pop <= hi))[None, :]
        n = rel.sum(1)
        out[name] = (np.where(n > 0, (rel & got).sum(1) / np.maximum(n, 1), np.nan), int(n.sum()), int((rel & got).sum()))
    return out


def cold_per_user(S, ctx, cand, seed=0):
    top = H.top_k(S, ctx, K, cand, np.random.default_rng(seed))
    hits = ctx.rel[np.arange(ctx.nU)[:, None], top].sum(1).astype(float)
    n = ctx.rel.sum(1)
    return np.where(n > 0, hits / K, np.nan), np.where(n > 0, hits / np.maximum(n, 1), np.nan)


def embed_changed(E, base, new):
    """Embeddings for the texts `new`; only the rows that differ from `base` are recomputed."""
    ix = [i for i, (a, b) in enumerate(zip(base, new)) if a != b]
    E2 = E.copy()
    E2[ix] = H.embed_texts([new[i] for i in ix])
    return E2, len(ix)


def run(log=print):
    R, M, T = H.load_data()
    nU, nI = int(R.u.max()) + 1, len(M)
    E = np.load("results/emb.npy")
    base = H.film_text(M, T)
    sample = list(range(0, nI, 500))                     # the saved embeddings must be reproducible
    drift = float(np.abs(H.embed_texts([base[i] for i in sample]) - E[sample]).max())
    assert drift < 1e-4, f"re-embedding differs from results/emb.npy by {drift}"
    log(f"re-embedding check: largest difference {drift:.1e}")

    bins = {n: {m: [] for m in METHODS} for n, _, _ in BINS}
    counts = {n: {m: [0, 0] for m in METHODS} for n, _, _ in BINS}
    cold = {x: {m: [] for m in COLD_METHODS} for x in "pr"}
    warm_tag = {x: {k: [] for k in ("content", "content_clean", "hybrid", "hybrid_clean", "walk")} for x in "pr"}
    cold_tag = {x: {k: [] for k in ("content", "content_clean", "hybrid", "hybrid_clean")} for x in "pr"}
    overall = {x: {m: [] for m in METHODS} for x in "pr"}
    removed, check, graphs = [], [], {}

    for s in SEEDS:
        saved = pickle.load(open(f"results/seed{s}.pkl", "rb"))
        par = saved["params"]
        rng = np.random.default_rng(s)                    # same draws, same order, as H.run_seed
        te = H.holdout_mask(R, 0.20, rng)
        H.holdout_mask(R[~te], 0.15, rng)
        cf = H.cold_films(R, rng)
        if par["k"] not in graphs:
            graphs[par["k"]] = H.knn_graph(E, par["k"])
        C = graphs[par["k"]]

        # ---- warm split --------------------------------------------------------------
        ctx = H.Ctx(R[~te], R[te], nU, nI)
        S = score(ctx, C, E, par)
        for m in METHODS:
            p, r = per_user(S[m], ctx)
            overall["p"][m].append(p)
            overall["r"][m].append(r)
            for n, (v, total, hit) in bin_recall(S[m], ctx).items():
                bins[n][m].append(v)
                counts[n][m][0] += total
                counts[n][m][1] += hit

        hidden = R[te][["userId", "movieId"]]
        leak = T.merge(hidden, on=["userId", "movieId"], how="left", indicator=True)["_merge"].values == "both"
        E2, nfilm = embed_changed(E, base, H.film_text(M, T[~leak]))
        S2 = {"content_clean": H.content_profile_scores(ctx, E2),
              "hybrid_clean": H.rwr_scores(ctx, H.knn_graph(E2, par["k"]), par["lam"], par["c"])}
        for key, sc in (("content", S[CONTENT]), ("hybrid", S[HYB]), ("walk", S[WALK]), *S2.items()):
            p, r = per_user(sc, ctx)
            warm_tag["p"][key].append(p)
            warm_tag["r"][key].append(r)

        # ---- cold start ---------------------------------------------------------------
        cand = np.zeros(nI, bool)
        cand[cf] = True
        m_cold = R.i.isin(cf).values
        ctx_c = H.Ctx(R[~m_cold], R[m_cold], nU, nI)
        Sc = {"Random": np.random.default_rng(s).random((nU, nI)).astype(np.float32),
              ICF: H.item_cf_scores(ctx_c),
              WALK: H.rwr_scores(ctx_c, C, 0.0, par["c"]),
              CONTENT: H.content_profile_scores(ctx_c, E),
              HYB: H.rwr_scores(ctx_c, C, par["lam"], par["c"])}
        for m in COLD_METHODS:
            p, r = cold_per_user(Sc[m], ctx_c, cand)
            cold["p"][m].append(p)
            cold["r"][m].append(r)
            for x, v in (("p", p), ("r", r)):
                check.append(abs(float(np.nanmean(v)) - float(saved["cold_main"][m][x])))

        cold_ids = set(M.movieId[cf])
        drop = T.movieId.isin(cold_ids).values
        E3, nfilm_c = embed_changed(E, base, H.film_text(M, T[~drop]))
        S3 = {"content": Sc[CONTENT], "hybrid": Sc[HYB],
              "content_clean": H.content_profile_scores(ctx_c, E3),
              "hybrid_clean": H.rwr_scores(ctx_c, H.knn_graph(E3, par["k"]), par["lam"], par["c"])}
        for key, sc in S3.items():
            p, r = cold_per_user(sc, ctx_c, cand)
            cold_tag["p"][key].append(p)
            cold_tag["r"][key].append(r)

        removed.append(dict(seed=s, warm_tags=int(leak.sum()), warm_films=nfilm,
                            cold_tags=int(drop.sum()), cold_films=nfilm_c, all_tags=int(len(T))))
        log(f"split {s} done: {removed[-1]}")

    log(f"reproduction of saved cold-start scores: largest absolute difference = {max(check):.2e} over {len(check)} numbers")
    assert max(check) < 1e-6, "cold-start scores do not match results/seed*.pkl"

    rng = np.random.default_rng(0)
    out = {"removed": removed, "worst_cold_reproduction_error": max(check), "overall": {}, "items": [], "cold": {}, "tags": {}}

    for x in "pr":
        U = {m: user_mean(overall[x][m]) for m in METHODS}
        diff = {m: paired(U[HYB], U[m], rng) for m in METHODS if m != HYB}
        out["overall"][x] = dict(mean={m: float(np.nanmean(U[m])) for m in METHODS}, diff=diff,
                                 verdict=verdict([diff[ICF]["ci"], diff[CONTENT]["ci"]]))

    for n, _, _ in BINS:
        U = {m: user_mean(bins[n][m]) for m in METHODS}
        diff = {m: paired(U[HYB], U[m], rng) for m in METHODS if m != HYB}
        out["items"].append(dict(
            bin=n, users=int(np.isfinite(U[HYB]).sum()), hidden_liked=counts[n][HYB][0],
            hits={m: counts[n][m][1] for m in METHODS},
            recall={m: float(np.nanmean(U[m])) for m in METHODS}, diff=diff,
            verdict=verdict([diff[ICF]["ci"], diff[CONTENT]["ci"]])))

    for x in "pr":
        U = {m: user_mean(cold[x][m]) for m in COLD_METHODS}
        diff = {m: paired(U[HYB], U[m], rng) for m in COLD_METHODS if m != HYB}
        out["cold"][x] = dict(mean={m: float(np.nanmean(U[m])) for m in COLD_METHODS}, diff=diff,
                              verdict=verdict([diff[ICF]["ci"], diff[CONTENT]["ci"]]))

    for setting, D in (("warm", warm_tag), ("cold", cold_tag)):
        out["tags"][setting] = {}
        for x in "pr":
            U = {k: user_mean(v) for k, v in D[x].items()}
            res = dict(mean={k: float(np.nanmean(v)) for k, v in U.items()},
                       content_change=paired(U["content_clean"], U["content"], rng),
                       hybrid_change=paired(U["hybrid_clean"], U["hybrid"], rng),
                       hybrid_clean_minus_content_clean=paired(U["hybrid_clean"], U["content_clean"], rng))
            if setting == "warm":
                res["hybrid_clean_minus_walk"] = paired(U["hybrid_clean"], U["walk"], rng)
            out["tags"][setting][x] = res
    return out


def save(out):
    json.dump(out, open("results/extra_checks.json", "w"), indent=1)


if __name__ == "__main__":
    out = run()
    save(out)
    f = lambda d: f"{d['mean']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]"
    for x, v in out["overall"].items():
        print(f"\noverall {x}@10 verdict {v['verdict']}")
        for m in METHODS:
            print(f"  {m:28s} {v['mean'][m]:.4f}" + ("" if m == HYB else f"   hybrid - it {f(v['diff'][m])}"))
    for G in out["items"]:
        print(f"\nfilms with {G['bin']} training ratings: {G['hidden_liked']} hidden liked, {G['users']} users, verdict {G['verdict']}")
        for m in METHODS:
            print(f"  {m:28s} recall {G['recall'][m]:.4f} hits {G['hits'][m]:5d}" + ("" if m == HYB else f"   hybrid - it {f(G['diff'][m])}"))
    for x, v in out["cold"].items():
        print(f"\ncold {x}@10 verdict {v['verdict']}")
        for m in COLD_METHODS:
            print(f"  {m:28s} {v['mean'][m]:.4f}" + ("" if m == HYB else f"   hybrid - it {f(v['diff'][m])}"))
    for setting, D in out["tags"].items():
        for x, v in D.items():
            print(f"\ntags {setting} {x}@10 " + json.dumps({k: round(a, 4) for k, a in v["mean"].items()}))
            for k in v:
                if k != "mean":
                    print(f"  {k:36s} {f(v[k])}")
