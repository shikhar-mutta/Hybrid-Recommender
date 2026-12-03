"""Compare the methods for users with few and with many ratings  (run from the project root).

Same 3 train/test splits and validation-tuned hyper-parameters as the main experiment
(results/seed*.pkl).  Users are cut into quartiles by their number of TRAINING ratings.
Each user's precision@10 / recall@10 is averaged over the splits; differences between
methods are paired per user, with 95% bootstrap intervals.

Writes results/activity_groups.csv (means) and results/activity_groups.json (everything).
"""
import os, sys, json, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np, pandas as pd
import hybrid_rec as H

SEEDS = [0, 1, 2]
K = 10
NBOOT = 10000
HYB, ICF, CONTENT, WALK = "Hybrid RWR", "Item-based CF", "Content only (profile)", "RWR (ratings only)"
METHODS = ["Popularity", ICF, CONTENT, WALK, "RWR + popularity discount", HYB]
GROUPS = ["Q1 (fewest)", "Q2", "Q3", "Q4 (most)"]


def per_user(S, ctx, k=K, seed=0):
    """precision@k and recall@k of every user; NaN for users with no hidden liked film."""
    top = H.top_k(S, ctx, k, None, np.random.default_rng(seed))
    hits = ctx.rel[np.arange(ctx.nU)[:, None], top].sum(1).astype(float)
    nrel = ctx.rel.sum(1)
    ok = nrel > 0
    p = np.where(ok, hits / k, np.nan)
    r = np.where(ok, hits / np.maximum(nrel, 1), np.nan)
    return p, r


def score(ctx, C, E, par):
    walk = H.rwr_scores(ctx, C, 0.0, par["c"])
    return {
        "Popularity": H.popularity_scores(ctx),
        ICF: H.item_cf_scores(ctx),
        CONTENT: H.content_profile_scores(ctx, E),
        WALK: walk,
        "RWR + popularity discount": H.debias(walk, ctx.pop, par["beta_cf"]),
        HYB: H.rwr_scores(ctx, C, par["lam"], par["c"]),
    }


def boot_means(x, rng, n=NBOOT):
    """Bootstrap distribution of the mean of x (users resampled with replacement)."""
    return x[rng.integers(0, len(x), (n, len(x)))].mean(1)


def interval(d):
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def verdict(cis):
    """Hybrid against BOTH single representations."""
    if all(lo > 0 for lo, hi in cis):
        return "win"
    if any(hi < 0 for lo, hi in cis):
        return "loss"
    return "no clear difference"


def run(log=print):
    R, M, T = H.load_data()
    nU, nI = int(R.u.max()) + 1, len(M)
    E = np.load("results/emb.npy")
    P = {m: {n: [] for n in METHODS} for m in "pr"}
    ntrain, check, graphs = [], [], {}
    for s in SEEDS:
        saved = pickle.load(open(f"results/seed{s}.pkl", "rb"))
        par = saved["params"]
        te = H.holdout_mask(R, 0.20, np.random.default_rng(s))      # same first draw as H.run_seed
        ctx = H.Ctx(R[~te], R[te], nU, nI)
        ntrain.append(np.bincount(R[~te].u, minlength=nU))
        if par["k"] not in graphs:
            graphs[par["k"]] = H.knn_graph(E, par["k"])
        for n, S in score(ctx, graphs[par["k"]], E, par).items():
            p, r = per_user(S, ctx)
            P["p"][n].append(p)
            P["r"][n].append(r)
            for m, v in (("p", p), ("r", r)):
                check.append(dict(seed=s, method=n, metric=m, new=float(np.nanmean(v)), saved=float(saved["main"][n][m])))
        log(f"split {s} scored")
    assert all((x == ntrain[0]).all() for x in ntrain)             # a user's training count is the same in every split
    ntrain = ntrain[0]
    worst = max(abs(c["new"] - c["saved"]) for c in check)
    log(f"reproduction of saved overall scores: largest absolute difference = {worst:.2e} over {len(check)} numbers")
    assert worst < 1e-6, "overall scores do not match results/seed*.pkl"

    # users x methods, averaged over the splits in which the user can be evaluated
    stack = {m: {n: np.array(v) for n, v in P[m].items()} for m in "pr"}
    cnt = np.isfinite(stack["p"][HYB]).sum(0)
    valid = cnt > 0
    U = {m: {n: np.nansum(v, 0)[valid] / cnt[valid] for n, v in stack[m].items()} for m in "pr"}
    nt = ntrain[valid]
    cuts = np.quantile(ntrain, [0.25, 0.5, 0.75])                  # quartiles over all users
    g = np.searchsorted(cuts, nt, side="left")

    rng = np.random.default_rng(0)
    out = {"k": K, "seeds": SEEDS, "n_boot": NBOOT, "cuts": cuts.tolist(), "n_users": int(valid.sum()),
           "worst_reproduction_error": worst, "groups": []}
    gain_boot = {m: [] for m in "pr"}
    for gi, name in enumerate(GROUPS):
        ix = g == gi
        G = dict(name=name, users=int(ix.sum()), min_train=int(nt[ix].min()), max_train=int(nt[ix].max()),
                 mean={m: {n: float(U[m][n][ix].mean()) for n in METHODS} for m in "pr"}, diff={}, verdict={})
        for m in "pr":
            G["diff"][m] = {}
            draws = rng.integers(0, ix.sum(), (NBOOT, ix.sum()))     # one set of resampled users per group and metric
            for n in METHODS:
                if n == HYB:
                    continue
                d = (U[m][HYB] - U[m][n])[ix]
                b = d[draws].mean(1)
                G["diff"][m][n] = {"mean": float(d.mean()), "ci": interval(b)}
                if n == WALK:
                    gain_boot[m].append(b)
            G["verdict"][m] = verdict([G["diff"][m][ICF]["ci"], G["diff"][m][CONTENT]["ci"]])
            # the same gain as a share of the ratings-only walk's score (groups differ a lot in scale)
            walk_boot = U[m][WALK][ix][draws].mean(1)
            G.setdefault("relative_gain", {})[m] = {
                "mean": G["diff"][m][WALK]["mean"] / G["mean"][m][WALK],
                "ci": interval(gain_boot[m][-1] / walk_boot)}
        out["groups"].append(G)

    # expectation: the gain from content edges (hybrid - ratings-only walk) is largest for the least active users
    out["q1_gain_minus_other"] = {}
    for m in "pr":
        g0 = out["groups"][0]["diff"][m][WALK]["mean"]
        out["q1_gain_minus_other"][m] = {
            GROUPS[j]: {"mean": g0 - out["groups"][j]["diff"][m][WALK]["mean"], "ci": interval(gain_boot[m][0] - gain_boot[m][j])}
            for j in (1, 2, 3)}
    return out


def table(out):
    rows = []
    for G in out["groups"]:
        for n in METHODS:
            rows.append(dict(group=G["name"], users=G["users"], train_ratings=f"{G['min_train']}-{G['max_train']}",
                             method=n, precision_at_10=G["mean"]["p"][n], recall_at_10=G["mean"]["r"][n]))
    return pd.DataFrame(rows)


def save(out):
    json.dump(out, open("results/activity_groups.json", "w"), indent=1)
    table(out).to_csv("results/activity_groups.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    out = run()
    save(out)
    pd.set_option("display.width", 200)
    t = table(out)
    for m in ["precision_at_10", "recall_at_10"]:
        print(f"\n{m}")
        print(t.pivot(index="method", columns="group", values=m).loc[METHODS, GROUPS].round(4).to_string())
    for G in out["groups"]:
        print(f"\n{G['name']}: {G['users']} users, {G['min_train']}-{G['max_train']} training ratings")
        for m in "pr":
            for n, d in G["diff"][m].items():
                print(f"  {m}@10 hybrid - {n:28s} {d['mean']:+.4f}  [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]")
            print(f"  {m}@10 verdict vs both single representations: {G['verdict'][m]}")
    print("\ngain from content edges relative to the ratings-only walk")
    for G in out["groups"]:
        for m, d in G["relative_gain"].items():
            print(f"  {m}@10 {G['name']:12s} {d['mean']:+.1%}  [{d['ci'][0]:+.1%}, {d['ci'][1]:+.1%}]")
    print("\n(Q1 gain from content edges) - (gain in other group)")
    for m, v in out["q1_gain_minus_other"].items():
        for n, d in v.items():
            print(f"  {m}@10 vs {n:10s} {d['mean']:+.4f}  [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]")
