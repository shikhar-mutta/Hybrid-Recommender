import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# AIM608 End-term Project 4 — A Hybrid Recommender on a User–Film–Content Graph

**What this notebook does.** It builds and evaluates, on MovieLens *latest-small*, every item in the brief:

| Brief item | Where |
|---|---|
| Warm-up: personalised PageRank by power iteration | §2 |
| 1. Collaborative filtering (item-based; random walk with restart) | §4, §5 |
| 2. Content similarity (sentence-transformers, k-NN film graph) | §3 |
| 3. The hybrid (random walk on both edge types, vary content weight) | §5, §7 |
| Demo (side-by-side recommendations; new film with no ratings) | §10 |
| Measures: accuracy, cold start, popularity, communities of taste, weight of content | §6–§9 |

**Protocol.** Every number comes from code in `src/hybrid_rec.py`, executed here. Ratings are split **before any edge is built** (20 % of each user's ratings hidden; a further 15 % of the remaining training ratings is used as a validation set for choosing hyper-parameters, so the test set is never used for tuning). A film is *liked* if rated ≥ 4. Results are averaged over 3 random splits (seeds 0, 1, 2).

**GenAI declaration.** Claude Code (Anthropic, model Claude Sonnet 5.5) was used to help write the code and the report.
**Libraries.** numpy, scipy, pandas, scikit-learn, networkx, matplotlib, sentence-transformers (`all-MiniLM-L6-v2`, Reimers & Gurevych 2019). Full references are in the report.
""")

code(r"""
import sys, os, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.sparse.linalg as spl
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import hybrid_rec as H

os.makedirs("report/figs", exist_ok=True); os.makedirs("report/tables", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10})
COL = {"Popularity":"#9e9e9e","Item-based CF":"#1f77b4","Content only (profile)":"#2ca02c",
       "RWR (ratings only)":"#ff7f0e","Hybrid RWR":"#d62728","Random":"#bdbdbd"}
def savefig(name):
    plt.savefig(f"report/figs/{name}.pdf", bbox_inches="tight"); plt.savefig(f"report/figs/{name}.png", dpi=200, bbox_inches="tight")

R, M, T = H.load_data()
nU, nI = int(R.u.max()) + 1, len(M)
print(f"{nU} users, {nI} films ({R.i.nunique()} rated), {len(R)} ratings, {len(T)} tag applications")
print(f"density of the rating matrix: {len(R)/(nU*nI):.4f}")
""")

md(r"""
## 1. The data and the network

*Users* and *films* are nodes; a *rating* is an edge weighted by the rating; two films are joined by a *content edge* if their content is similar. First, what the rating network looks like — it has the heavy tails typical of real bipartite networks.
""")

code(r"""
udeg = R.groupby("u").size(); fdeg = R.groupby("i").size()
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ax[0].hist(R.rating, bins=np.arange(.25, 5.5, .5), color="#1f77b4"); ax[0].set_xlabel("rating"); ax[0].set_ylabel("count"); ax[0].set_title("Ratings")
for d, nm, c in [(udeg, "users", "#d62728"), (fdeg, "films", "#1f77b4")]:
    s = np.sort(d.values)[::-1]; ax[1].loglog(np.arange(1, len(s)+1), s, ".", ms=3, label=nm, color=c)
ax[1].set_xlabel("rank"); ax[1].set_ylabel("degree"); ax[1].set_title("Degree–rank (log–log)"); ax[1].legend()
cum = np.sort(fdeg.values)[::-1].cumsum() / fdeg.sum()
ax[2].plot(np.arange(1, len(cum)+1)/len(cum)*100, cum*100); ax[2].set_xlabel("% of films (most rated first)"); ax[2].set_ylabel("% of ratings"); ax[2].set_title("Concentration")
plt.tight_layout(); savefig("fig_data"); plt.show()
top10pct = fdeg.sort_values(ascending=False).iloc[:int(.1*len(fdeg))].sum()/fdeg.sum()
print(f"top 10% most-rated films receive {top10pct:.1%} of all ratings; median film has {int(fdeg.median())} ratings; "
      f"{(fdeg<5).mean():.0%} of rated films have fewer than 5 ratings; {(M.movieId.isin(R.movieId)==False).sum()} films have none.")
""")

md(r"""
## 2. Warm-up — random walk with restart by power iteration

On the **user–film graph alone** (no content edges) we compute personalised PageRank from one user. The walker, from a node, follows an edge with probability proportional to its weight and, at every step, jumps back to the start user with probability $c$:
$$ r \;\leftarrow\; (1-c)\,P\,r + c\,e_u ,\qquad P=\text{column-stochastic transition matrix}. $$
We check the implementation in **three independent ways**: (i) the iteration converges geometrically at rate $1-c$; (ii) it equals the closed-form solution $r=c\,(I-(1-c)P)^{-1}e_u$; (iii) it matches the visit frequencies of an actual simulated random walk. Then we check the brief's question: *do films rated highly by users similar to this user rank near the top?*
""")

code(r"""
ctx_full = H.Ctx(R, R.iloc[:0], nU, nI)                 # all ratings; no test set (used for warm-up, demo, communities)
C0 = sp.csr_matrix((nI, nI))                              # no content edges -> pure user-film graph
P0 = H.build_P(ctx_full.A, C0, 0.0).astype(np.float64)
u0 = 104                                                  # userId 105: loves both 3 Idiots and Taare Zameen Par (the brief's example)
c = 0.15
r, hist = H.power_iteration(P0, u0, c=c)
N = P0.shape[0]; e = np.zeros(N); e[u0] = 1
r_exact = c * spl.spsolve(sp.identity(N, format="csc") - (1-c)*P0.tocsc(), e)
r_mc = H.monte_carlo_rwr(P0, u0, c=c)
print(f"power iteration: {len(hist)} iterations to L1-change < 1e-12;  sum(r) = {r.sum():.12f}")
print(f"max |power iteration − exact solve|       = {np.abs(r - r_exact).max():.2e}")
print(f"Spearman(power iteration, Monte-Carlo walk) over films = {spearmanr(r[nU:], r_mc[nU:])[0]:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].semilogy(hist); ax[0].plot(hist[0]*(1-c)**np.arange(len(hist)), "--", color="gray", label=r"$(1-c)^t$"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("L1 change"); ax[0].legend(); ax[0].set_title("Convergence")
ax[1].loglog(r_exact[nU:]+1e-12, r[nU:]+1e-12, ".", ms=2); ax[1].set_xlabel("exact solve"); ax[1].set_ylabel("power iteration"); ax[1].set_title("Same vector")
plt.tight_layout(); savefig("fig_warmup"); plt.show()
""")

code(r"""
title = M.title.values
A = ctx_full.A
film_r = r[nU:].copy(); film_r[ctx_full.seen_c[ctx_full.seen_r == u0]] = -1       # unseen films only
top = np.argsort(-film_r)[:10]
# "similar users" = the other users the walker visits most
nbrs = np.argsort(-r[:nU])[1:31]
Anb = A[nbrs]
nb_cnt = np.asarray((Anb > 0).sum(0)).ravel(); nb_sum = np.asarray(Anb.sum(0)).ravel()
tab = pd.DataFrame({"film": title[top], "RWR score": film_r[top].round(5), "rated by (of 30 nearest users)": nb_cnt[top],
                    "their mean rating": (nb_sum[top]/np.maximum(nb_cnt[top], 1)).round(2), "ratings overall": ctx_full.pop[top]})
print("User 105 rated (>=4.5):", ", ".join(title[A[u0].indices[A[u0].data >= 4.5]][:8]), "...")
display(tab)
# systematic check: neighbours' mean rating of RWR-top-10 vs. 10 random unseen films
rng = np.random.default_rng(0); unseen = np.where(film_r >= 0)[0]
def nb_mean(ix): m = nb_cnt[ix] > 0; return (nb_sum[ix][m]/nb_cnt[ix][m]).mean(), m.mean()
print("RWR top-10 : mean rating by similar users = %.2f (share rated by any of them %.0f%%)" % (nb_mean(top)[0], 100*nb_mean(top)[1]))
rand = np.mean([nb_mean(rng.choice(unseen, 10, replace=False))[0] for _ in range(200)])
print("random 10  : mean rating by similar users = %.2f (over those they rated)" % rand)
""")

md(r"""
## 3. Content similarity — sentence embeddings and a k-NN film graph

Each film is described by a short text: *title + genres + user tags* (tags exist for ≈ 1.6 k films only, which is exactly why many films are content-poor). The text is embedded with `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dimensions), vectors are L2-normalised, and each film is linked to its **k most similar films** by cosine similarity (the graph is symmetrised: an edge is kept if either film lists the other).
""")

code(r"""
texts = H.film_text(M, T)
E = H.embed_texts(texts, cache="results/emb.npy")
print(E.shape); print(texts[0]); print(texts[M.index[M.title.str.startswith("3 Idiots")][0]])
KS = [5, 10, 20, 40]
Cs = {k: H.knn_graph(E, k) for k in KS}
C20 = Cs[20]
print({k: f"{Cs[k].nnz//2} edges" for k in KS})
def neighbours(name, n=6):
    i = M.index[M.title.str.contains(name, regex=False)][0]
    row = C20[i].toarray().ravel(); j = np.argsort(-row)[:n]
    return pd.DataFrame({"film": title[j], "genres": M.genres.values[j], "cosine": row[j].round(3)})
for nm in ["3 Idiots", "Toy Story (1995)", "Like Stars on Earth"]:
    print("\nNearest content neighbours of", nm); display(neighbours(nm))
""")

code(r"""
# Does the embedding capture genre?  Jaccard of genre sets: content neighbours vs random pairs.
G = M.genres.str.split("|").apply(set).values
jac = lambda a, b: len(a & b) / max(len(a | b), 1)
rng = np.random.default_rng(0); idx = rng.choice(nI, 3000, replace=False)
nb_j = np.mean([jac(G[i], G[np.argmax(C20[i].toarray().ravel())]) for i in idx])
rd_j = np.mean([jac(G[i], G[j]) for i, j in zip(idx, rng.choice(nI, 3000))])
print(f"mean genre Jaccard: nearest content neighbour {nb_j:.2f}  vs  random film {rd_j:.2f}")
""")

md(r"""
## 4. Collaborative filtering and the hybrid — the models

All models return a score for every (user, film) pair; films the user already rated in *training* are excluded.

* **Popularity** (baseline) — recommend the most-rated films the user has not rated.
* **Item-based CF** — project the user–film graph onto films: $S=\tilde A^{\top}\tilde A$ with rating columns L2-normalised (cosine; raw co-rating counts would simply favour popular films). Score = sum of similarities to the films the user liked.
* **RWR (ratings only)** — personalised PageRank from the user on the user–film graph.
* **Content only** — cosine between a film's embedding and the user's liked-film profile (no graph).
* **Hybrid RWR** — the same walk on the graph with **both** edge types. From a film the walker takes a *content edge* with probability $\lambda$ and a *rating edge* with probability $1-\lambda$ (so $\lambda$ is the weight of content against rating edges). A film with no ratings can only be left through content edges — this is what makes cold-start films reachable.
**Hyper-parameters** (restart probability $c$, content weight $\lambda$) are chosen on the validation split only. Number of content neighbours: $k=20$.
""")

md(r"""
## 5. Run the experiments (3 random splits)

`src/run_all.py` runs, for each seed: split → tune on validation → all methods on test → λ sweep → k sweep → c sweep → cold-start experiment. Results are cached in `results/seed*.pkl` (delete them to re-run; ≈ 3 min).
""")

code(r"""
from run_all import run_all
res = run_all([0, 1, 2])
for s in res: print("seed", s["seed"], "tuned on validation:", s["params"])
""")

code(r"""
def agg(getter, fmt="{:.3f}"):
    # getter(result) -> value; returns mean, std over seeds
    v = np.array([getter(s) for s in res], float); return v.mean(), v.std(ddof=0)
def table(section, metrics, names, fmt="{:.3f}", extra=None):
    rows = {}
    for n in names:
        rows[n] = {lab: "%s ± %s" % (fmt.format(agg(lambda s: s[section][n][m])[0]), fmt.format(agg(lambda s: s[section][n][m])[1]))
                   for m, lab in metrics.items()}
    return pd.DataFrame(rows).T
def meanstd(section, n, m): return agg(lambda s: s[section][n][m])
""")

md(r"""
## 6. Accuracy — hide 20 % of each user's ratings

precision@10 = fraction of the 10 recommended films that the user liked in the hidden set; recall@10 = fraction of the user's hidden liked films found in the top 10 (NDCG@10 added as a rank-aware summary). Mean ± s.d. over 3 splits; ≈ 600 users per split.
""")

code(r"""
names = list(res[0]["main"].keys())
acc = table("main", {"p": "precision@10", "r": "recall@10", "ndcg": "NDCG@10"}, names)
display(acc)
open("report/tables/accuracy.tex", "w").write(acc.to_latex(escape=True, column_format="lccc"))
fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(names)); w = .38
for j, (m, lab, a) in enumerate([("p", "precision@10", 1), ("r", "recall@10", .55)]):
    mu = [meanstd("main", n, m)[0] for n in names]; sd = [meanstd("main", n, m)[1] for n in names]
    ax.bar(x + (j-.5)*w, mu, w, yerr=sd, color=[COL[n] for n in names], alpha=a, label=lab, capsize=2)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=28, ha="right"); ax.set_ylabel("score"); ax.set_title("Accuracy at k = 10 (dark = precision, light = recall)")
plt.tight_layout(); savefig("fig_accuracy"); plt.show()
""")

md(r"""
## 7. The weight of content — at what λ does accuracy peak?

λ = 0 is the ratings-only walk; λ = 1 means a walker on a film always follows content edges (users re-enter only through the restart). Left: accuracy on **warm** films (the standard hold-out). Right: tail share (fraction of recommendations outside the top 10 % most-rated films).
""")

code(r"""
lams = H.LAMS
def curve(section, m): return np.array([[s[section][l][m] for l in lams] for s in res])
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for m, lab, col in [("p", "precision@10", "#d62728"), ("r", "recall@10", "#1f77b4")]:
    cv = curve("lam_sweep", m); ax[0].errorbar(lams, cv.mean(0), cv.std(0), marker="o", ms=3, label=lab, color=col, capsize=2)
ax[0].set_xlabel("weight of content edges λ"); ax[0].set_title("Warm films: accuracy vs λ"); ax[0].legend()
ax[0].set_xscale("symlog", linthresh=.05)
cv = curve("lam_sweep", "tail"); ax[1].errorbar(lams, cv.mean(0), cv.std(0), marker="o", ms=3, color="#9467bd", capsize=2)
ax[1].set_xscale("symlog", linthresh=.05); ax[1].set_xlabel("λ"); ax[1].set_title("Share of recs outside top-10% popular")
cv = curve("cold_sweep", "r"); ax[2].errorbar(lams, cv.mean(0), cv.std(0), marker="s", ms=3, color="#2ca02c", capsize=2, label="recall@10 (cold films)")
cv = curve("cold_sweep", "p"); ax[2].errorbar(lams, cv.mean(0), cv.std(0), marker="o", ms=3, color="#ff7f0e", capsize=2, label="precision@10 (cold films)")
ax[2].set_xscale("symlog", linthresh=.05); ax[2].set_xlabel("λ"); ax[2].set_title("Cold-start films vs λ"); ax[2].legend()
plt.tight_layout(); savefig("fig_lambda"); plt.show()
cvp = curve("lam_sweep", "p")
sw = pd.DataFrame({"λ": [f"{l:g}" for l in lams], "precision@10": [f"{a:.4f} ± {b:.4f}" for a, b in zip(cvp.mean(0), cvp.std(0))],
                   "recall@10": [f"{a:.4f}" for a in curve("lam_sweep", "r").mean(0)],
                   "tail share": [f"{a:.3f}" for a in curve("lam_sweep", "tail").mean(0)],
                   "cold recall@10": [f"{a:.4f}" for a in curve("cold_sweep", "r").mean(0)]})
display(sw); open("report/tables/lambda.tex", "w").write(sw.to_latex(index=False, escape=True, column_format="lcccc"))
best = [lams[int(np.argmax(cvp[i]))] for i in range(len(res))]
print("argmax of precision@10 over λ for each split:", best, "| of the mean curve:", lams[int(np.argmax(cvp.mean(0)))])
print("gain of best λ over λ=0 (paired, per split):", np.round(cvp.max(1) - cvp[:, 0], 4))
""")

code(r"""
# robustness: number of content neighbours k, and restart probability c (hybrid, at the validated lambda)
ks = list(res[0]["k_sweep"].keys()); cs = list(res[0]["c_sweep"].keys())
kk = pd.DataFrame({"k": ks, "precision@10": [f"{agg(lambda s: s['k_sweep'][k]['p'])[0]:.4f}" for k in ks],
                   "recall@10": [f"{agg(lambda s: s['k_sweep'][k]['r'])[0]:.4f}" for k in ks]})
cc = pd.DataFrame({"c": [f"{c:g}" for c in cs], "precision@10": [f"{agg(lambda s: s['c_sweep'][c]['p'])[0]:.4f}" for c in cs],
                   "recall@10": [f"{agg(lambda s: s['c_sweep'][c]['r'])[0]:.4f}" for c in cs]})
display(kk); display(cc)
kk.to_latex("report/tables/ksweep.tex", index=False, column_format="lcc"); cc.to_latex("report/tables/csweep.tex", index=False, column_format="lcc")
""")

md(r"""
## 8. Cold start — hide *all* ratings of 10 % of the films

We choose 10 % of the films that have ≥ 5 ratings, delete every rating of those films from training (they become isolated from users in the rating graph) and rank **only these cold films** for every user (the "new releases shelf" scenario); relevant = the user liked the film (hidden rating ≥ 4). Pure collaborative methods have no information about these films, so their ranking is random — the *Random* row shows what chance gives. We also measure the **reverse direction** from the brief: for each cold film, rank users and measure precision@10 over the users who liked it (*lift* = precision divided by the film's base rate of likers, so random ≈ 1).
""")

code(r"""
cnames = list(res[0]["cold_main"].keys())
cold = table("cold_main", {"p": "precision@10", "r": "recall@10", "ndcg": "NDCG@10", "user_p": "user-side P@10"}, cnames)
cold["user-side lift"] = [ "%.2f ± %.2f" % meanstd("cold_main", n, "user_lift") for n in cnames]
print("cold films per split:", [s["n_cold"] for s in res]); display(cold)
open("report/tables/cold.tex", "w").write(cold.to_latex(escape=True, column_format="lccccc"))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
for a, m, lab in [(ax[0], "r", "recall@10 (rank cold films per user)"), (ax[1], "user_lift", "lift of precision@10 (rank users per cold film)")]:
    mu = [meanstd("cold_main", n, m)[0] for n in cnames]; sd = [meanstd("cold_main", n, m)[1] for n in cnames]
    a.bar(range(len(cnames)), mu, yerr=sd, color=[COL[n] for n in cnames], capsize=2); a.set_xticks(range(len(cnames))); a.set_xticklabels(cnames, rotation=30, ha="right"); a.set_title(lab, fontsize=9)
plt.tight_layout(); savefig("fig_cold"); plt.show()
""")

md(r"""
## 9. Popularity — do the methods recommend mostly popular films?

*Tail share* = fraction of the recommended films outside the top 10 % most-rated films (so a method that only recommends blockbusters scores ≈ 0). We also report *coverage* (fraction of the whole catalogue that appears in at least one user's top 10) and the mean log-popularity of recommended films.
""")

code(r"""
pop = table("main", {"tail": "outside top-10% popular", "coverage": "catalogue coverage", "mean_pop": "mean log(1+#ratings)"}, names)
pop.insert(0, "precision@10", [f"{meanstd('main', n, 'p')[0]:.3f}" for n in names])
display(pop); open("report/tables/popularity.tex", "w").write(pop.to_latex(escape=True, column_format="lcccc"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for a, m, lab in [(ax[0], "tail", "share of recommendations outside the top 10 % popular"), (ax[1], "coverage", "catalogue coverage")]:
    mu = [meanstd("main", n, m)[0] for n in names]; a.bar(range(len(names)), mu, color=[COL[n] for n in names])
    a.set_xticks(range(len(names))); a.set_xticklabels(names, rotation=30, ha="right"); a.set_title(lab, fontsize=9)
plt.tight_layout(); savefig("fig_popularity"); plt.show()
# accuracy–novelty trade-off along λ
cv_p, cv_t = curve("lam_sweep", "p").mean(0), curve("lam_sweep", "tail").mean(0)
plt.figure(figsize=(4.2, 3.2)); plt.plot(cv_t, cv_p, "o-"); [plt.annotate(f"λ={l}", (t, p), fontsize=7) for l, t, p in zip(lams, cv_t, cv_p) if l in (0, .1, .3, .6, 1)]
plt.xlabel("tail share"); plt.ylabel("precision@10"); plt.title("Accuracy vs. novelty along λ"); plt.tight_layout(); savefig("fig_tradeoff"); plt.show()
""")

md(r"""
## 10. Communities of taste — project onto users

Project the user–film graph onto **users** (cosine of mean-centred rating vectors; each user linked to their 15 most similar users), detect communities with Louvain, and ask whether the communities follow genres. We use the genre profile of each user = share of the films they *liked* in each genre. The communities are built from ratings only, so any genre structure is discovered, not imposed. Test: between-community spread of genre profiles against 2000 random relabelings of users that keep the community sizes (permutation test).
""")

code(r"""
Wuu = H.user_projection(R, nU, nI, k=15)
lab, Q = H.louvain(Wuu, seed=0)
sizes = np.bincount(lab); print("communities:", len(sizes), "sizes:", sizes.tolist(), "| modularity Q = %.3f" % Q)
genres = sorted({g for gs in M.genres for g in gs.split("|") if g != "(no genres listed)"})
GP = H.genre_profiles(R, M, nU, genres)
glob = GP.mean(0)
def spread(labels):
    return sum((labels == c).sum() * ((GP[labels == c].mean(0) - glob) ** 2).sum() for c in np.unique(labels))
obs = spread(lab); rng = np.random.default_rng(0)
null = np.array([spread(rng.permutation(lab)) for _ in range(2000)])
print("between-community genre spread: observed %.3f, permutation mean %.3f (sd %.3f), p = %.4f, z = %.1f" % (obs, null.mean(), null.std(), (1 + (null >= obs).sum()) / 2001, (obs-null.mean())/null.std()))
from sklearn.metrics import normalized_mutual_info_score as nmi
dom = GP.argmax(1); print("NMI(community, user's dominant genre) = %.3f (permutation mean %.3f)" % (nmi(lab, dom), np.mean([nmi(rng.permutation(lab), dom) for _ in range(200)])))
big = [c for c in range(len(sizes)) if sizes[c] >= 20]
lift = np.array([GP[lab == c].mean(0) / np.maximum(glob, 1e-9) for c in big])
fig, ax = plt.subplots(figsize=(9.5, 0.55*len(big)+1.6))
im = ax.imshow(np.log2(lift), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(genres))); ax.set_xticklabels(genres, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(len(big))); ax.set_yticklabels([f"C{c} (n={sizes[c]})" for c in big])
plt.colorbar(im, label="log2 lift of genre share vs all users"); ax.grid(False); plt.tight_layout(); savefig("fig_communities"); plt.show()
rows = []
for c in big:
    l = pd.Series(lift[big.index(c)], index=genres).sort_values(ascending=False)
    rows.append({"community": f"C{c}", "users": sizes[c], "over-represented genres": ", ".join(f"{g} ({v:.2f}×)" for g, v in l.head(3).items()),
                 "under-represented": ", ".join(f"{g} ({v:.2f}×)" for g, v in l.tail(2).items())})
com = pd.DataFrame(rows); display(com); open("report/tables/communities.tex", "w").write(com.to_latex(index=False, escape=True, column_format="llp{5cm}p{4cm}"))
""")

code(r"""
# Are the communities also *structurally* separated? share of user-user edge weight kept inside communities
Wc = Wuu.tocoo(); inside = Wc.data[lab[Wc.row] == lab[Wc.col]].sum() / Wc.data.sum()
print(f"share of user–user similarity inside communities: {inside:.2f}")
""")

md(r"""
## 11. Demo

We now use **all** ratings (no hidden test set), the validated hyper-parameters from split 0, and show what each method recommends for a real user — and then add films that nobody has rated.

### 11a. One user, every method side by side

User 105 rated *3 Idiots* and *Taare Zameen Par* (the example in the brief) highly. What should come next?
""")

code(r"""
p0 = res[0]["params"]; print("hyper-parameters:", p0)
Cm = Cs[p0["k"]]
S_icf = H.item_cf_scores(ctx_full); S_ct = H.content_profile_scores(ctx_full, E)
S_cf = H.rwr_scores(ctx_full, Cm, 0.0, p0["c"]); S_h = H.rwr_scores(ctx_full, Cm, p0["lam"], p0["c"])
demo_methods = {"Popularity": H.popularity_scores(ctx_full), "Item-based CF": S_icf, "RWR (ratings)": S_cf, "Content only": S_ct, "Hybrid RWR": S_h}
def show_user(u, k=10):
    liked = ctx_full.Liked[u]; fav = liked.indices[np.argsort(-liked.data)][:10]
    print(f"userId {u+1} — liked {liked.nnz} films; favourites:", "; ".join(title[fav]))
    tops = {n: H.top_k(S, ctx_full, k)[u] for n, S in demo_methods.items()}
    return pd.DataFrame({n: [f"{title[i]}  [{ctx_full.pop[i]}]" for i in t] for n, t in tops.items()}, index=range(1, k+1))
demo = show_user(104)
pd.set_option("display.max_colwidth", 60); display(demo)
demo.to_latex("report/tables/demo_user.tex", escape=True, column_format="l" + "p{2.6cm}"*5)
""")

md(r"""
The number in brackets is the film's number of ratings. Popularity, item-based CF and the plain walk return blockbusters; content-only returns films on the same subject but often unknown ones; the hybrid mixes both.

### 11b. A new film with no ratings --- which users should get it?

A new film has no rating edge, so collaborative methods cannot reach it at all. We add films that are **not in the data set**, described the way a catalogue would (title, genres, a few tags), embed their text, link each to its 20 nearest films, and run the hybrid walk from every user. Scores of a film are not comparable between users (a user with few ratings concentrates the walk), so, exactly as in the cold-start evaluation, we compare the new film with the other **new releases** (all films from 2015 on that the user has not seen): the user's *percentile* is the film's rank among them (1\,\% = first on that user's new-release shelf). We list the users it ranks highest for, and check the choice against **anchor films** that a sensible match should have liked (e.g.\ *Toy Story 4* should go to users who liked the earlier *Toy Story* films).
""")

code(r"""
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
yr = M.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float).values
recent = np.where(yr >= 2015)[0]; print(len(recent), "films from 2015 on form the 'new releases' shelf")
def idx_of(sub): return M.index[M.title.str.contains(sub, regex=False)].values
new_films = {
 "Toy Story 4 (2019)": ("Toy Story 4. Genres: Adventure, Animation, Children, Comedy, Fantasy. Tags: pixar, toys, fun", idx_of("Toy Story")),
 "John Wick: Chapter 3 (2019)": ("John Wick Chapter 3 Parabellum. Genres: Action, Crime, Thriller. Tags: assassin, hitman, gun fu, keanu reeves", idx_of("John Wick")),
 "Dangal (2016)": ("Dangal. Genres: Action, Drama. Tags: wrestling, sports, father daughter, india, inspirational, bollywood", np.concatenate([idx_of("Lagaan"), idx_of("3 Idiots"), idx_of("Taare Zameen Par"), idx_of("Slumdog")])),
}
def recommend_new_film(text, lam, c, k=20):
    e = st.encode([text], normalize_embeddings=True).astype(np.float32)
    E2 = np.vstack([E, e]); C2 = H.knn_graph(E2, k)
    A2 = sp.hstack([ctx_full.A, sp.csr_matrix((nU, 1), dtype=np.float32)], format="csr")
    S = H.rwr_all(H.build_P(A2, C2, lam), nU, c)                      # users x (films + 1)
    S[ctx_full.seen_r, ctx_full.seen_c] = -np.inf                     # drop films the user rated
    pool = np.append(recent, nI)                                       # new releases + the new film
    Sp = S[:, pool]
    s_new = Sp[:, -1]
    n_unseen = np.isfinite(Sp).sum(1)
    pct = ((Sp > s_new[:, None]).sum(1) + 1) / n_unseen * 100
    nb = np.argsort(-C2[nI].toarray().ravel())[:5]
    return s_new, pct, nb
rows, summ = [], []
for name, (text, anchors) in new_films.items():
    s_new, pct, nb = recommend_new_film(text, p0["lam"], p0["c"])
    print(f"=== {name} — content neighbours it was linked to: " + "; ".join(title[nb]))
    print(f"    pure CF: score is exactly 0 for all users; hybrid gives it a non-zero score for {(s_new>0).sum()} of {nU} users")
    order = np.argsort(pct)[:20]
    liked_anchor = np.asarray(ctx_full.Liked[:, anchors].sum(1)).ravel() > 0
    summ.append({"new film": name, "top-20 users who liked an anchor film": f"{liked_anchor[order].mean():.0%}",
                 "all users": f"{liked_anchor.mean():.0%}", "lift": f"{liked_anchor[order].mean()/liked_anchor.mean():.1f}x",
                 "median percentile of top-20": f"{np.median(pct[order]):.1f}%"})
    for u in order[:5]:
        fav = ctx_full.Liked[u].indices[np.argsort(-ctx_full.Liked[u].data)][:3]
        rows.append({"new film": name, "user": u+1, "percentile": f"{pct[u]:.1f}%", "user's top films": "; ".join(title[fav])})
summ = pd.DataFrame(summ); rows = pd.DataFrame(rows)
display(summ); display(rows)
summ.to_latex("report/tables/newfilm_summary.tex", index=False, escape=True, column_format="lcccc")
rows.to_latex("report/tables/newfilm_users.tex", index=False, escape=True, column_format="llcp{6cm}")
""")

md(r"""
**Anchor films:** *Toy Story 4*: every film with ``Toy Story'' in its title; *John Wick: Chapter 3*: the earlier *John Wick* films; *Dangal*: the four Indian films in the data (*Lagaan*, *3 Idiots*, *Taare Zameen Par*, *Slumdog Millionaire*).

### 11c. Hide a real film and recover its audience

A check against ground truth: we hide **all** ratings of five well-known films (plus a random 10 % of films, to form a pool), build the hybrid without them, and for each hidden film ask which users it would be sent to. Hits = users among the top 10 who really liked it; the expectation for random users is $10\times$ the share of users who liked the film.
""")

code(r"""
named = {n: int(idx_of(n)[0]) for n in ["Shrek (2001)", "Toy Story 2 (1999)", "Matrix, The (1999)", "Lion King, The (1994)", "Gladiator (2000)"]}
rng = np.random.default_rng(7)
cold = np.union1d(H.cold_films(R, rng), list(named.values()))
mk = R.i.isin(cold).values
ctx_c = H.Ctx(R[~mk], R[mk], nU, nI)
cand = np.zeros(nI, bool); cand[cold] = True
S_c = H.rwr_scores(ctx_c, Cm, p0["lam"], p0["c"])
S_icf_c = H.item_cf_scores(ctx_c)
cols = np.where(cand)[0]; pos = {j: k for k, j in enumerate(cols)}
def user_rank(S):
    Sc = S[:, cols].copy(); Sc[Sc == 0] = np.random.default_rng(0).random(int((Sc == 0).sum())) * 1e-30
    return np.argsort(np.argsort(-Sc, axis=1), axis=1)
rk_h, rk_c = user_rank(S_c), user_rank(S_icf_c)
rows = []
for n, j in named.items():
    likers = ctx_c.rel[:, j]; k = pos[j]
    th = np.argsort(rk_h[:, k] + np.random.default_rng(1).random(nU)*1e-3)[:10]
    tc = np.argsort(rk_c[:, k] + np.random.default_rng(1).random(nU)*1e-3)[:10]
    rows.append({"hidden film": n, "users who liked it": int(likers.sum()), "expected by chance (of 10)": f"{10*likers.mean():.1f}",
                 "hybrid hits (of 10)": int(likers[th].sum()), "item-CF hits (of 10)": int(likers[tc].sum())})
hid = pd.DataFrame(rows); display(hid)
print("mean hits: hybrid %.1f, item-CF %.1f, chance %.1f" % (hid["hybrid hits (of 10)"].mean(), hid["item-CF hits (of 10)"].mean(), hid["expected by chance (of 10)"].astype(float).mean()))
hid.to_latex("report/tables/hidden_films.tex", index=False, escape=True, column_format="lcccc")
""")

md(r"""
## 12. Accuracy by user activity — does the hybrid win where we expect?

**Expectation (stated before running).** Content edges should help most for users with **few** ratings: they have the fewest rating paths.

Same 3 splits and tuned hyper-parameters as §6 (the code first checks that it reproduces the §6 scores). Users are cut into quartiles by number of **training** ratings; each user's precision@10 and recall@10 is averaged over the splits, and differences are paired per user with 95 % bootstrap intervals. The ratings-only walk differs from the hybrid only in having no content edges, so *hybrid − ratings-only walk* is what content adds. A group is a **win** if the hybrid beats both item-based CF and content-only with intervals above zero. The intervals are not corrected for the number of comparisons. Precision and recall are on different scales in different groups (active users have more hidden films), so compare methods **within** a group; the relative gain was added to help compare across groups.
""")

code(r"""
sys.path.insert(0, "build")
import activity_groups as AG
act = AG.run(); AG.save(act)
AT = AG.table(act)
for col, lab in [("precision_at_10", "precision@10"), ("recall_at_10", "recall@10")]:
    print(lab); display(AT.pivot(index="method", columns="group", values=col).loc[AG.METHODS, AG.GROUPS].round(4))
""")

code(r"""
ci = lambda d, f="{:+.3f}": "%s [%s, %s]" % (f.format(d["mean"]), f.format(d["ci"][0]), f.format(d["ci"][1]))
rows = []
for G in act["groups"]:
    for m, lab in [("p", "precision@10"), ("r", "recall@10")]:
        rows.append({"group": G["name"], "metric": lab, "hybrid - item-CF": ci(G["diff"][m][AG.ICF]),
                     "hybrid - ratings-only walk": ci(G["diff"][m][AG.WALK]),
                     "relative to walk": "{:+.1%}".format(G["relative_gain"][m]["mean"]),
                     "vs both alone": G["verdict"][m]})
display(pd.DataFrame(rows))
print("Gain from content edges in Q1 minus gain in another group (positive would support the expectation):")
for m, lab in [("p", "precision@10"), ("r", "recall@10")]:
    for g, d in act["q1_gain_minus_other"][m].items():
        print(f"  {lab:13s} Q1 - {g:10s} {ci(d, '{:+.4f}')}")

# report table
SHORT = AG.METHODS
tex = {}
for m, lab in [("p", "P"), ("r", "R")]:
    for G in act["groups"]:
        tex[(lab, G["name"].split()[0])] = ["%.3f" % G["mean"][m][n] for n in SHORT]
tt = pd.DataFrame(tex, index=SHORT)
tt.columns = [f"{a}@10 {b}" for a, b in tt.columns]
open("report/tables/activity.tex", "w").write(tt.to_latex(escape=True, column_format="l" + "c"*8))
dt = pd.DataFrame([{"group": f"{G['name']} ({G['users']} users, {G['min_train']}-{G['max_train']} ratings)",
                    "P@10 gain": ci(G["diff"]["p"][AG.WALK]), "relative": "{:+.1%}".format(G["relative_gain"]["p"]["mean"]),
                    "R@10 gain": ci(G["diff"]["r"][AG.WALK]), "relative ": "{:+.1%}".format(G["relative_gain"]["r"]["mean"])}
                   for G in act["groups"]])
open("report/tables/activity_gain.tex", "w").write(dt.to_latex(index=False, escape=True, column_format="lcccc"))

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
x = np.arange(4)
for a, m, lab in [(ax[0], "p", "precision@10"), (ax[1], "r", "recall@10")]:
    for j, n in enumerate(SHORT):
        a.bar(x + (j - 2) * .15, [G["mean"][m][n] for G in act["groups"]], .15, color=COL[n], label=n)
    a.set_xticks(x); a.set_xticklabels(AG.GROUPS, fontsize=8); a.set_title(lab)
d = [G["diff"]["p"][AG.WALK] for G in act["groups"]]
ax[2].errorbar(x, [v["mean"] for v in d], yerr=[[v["mean"] - v["ci"][0] for v in d], [v["ci"][1] - v["mean"] for v in d]], fmt="o", color="#d62728", capsize=3)
ax[2].axhline(0, color="gray", lw=1); ax[2].set_xticks(x); ax[2].set_xticklabels(AG.GROUPS, fontsize=8); ax[2].set_title("precision@10 gain from content edges")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(.5, -.07))
plt.tight_layout(); savefig("fig_activity"); plt.show()
""")

md(r"""
**Verdict: the expectation is not supported.**

* In **precision@10** the gain from content edges is *smallest* for the least active users and largest for the most active; the Q1 − Q4 difference is clearly below zero. In **recall@10** the Q1 gain does not differ clearly from the other groups.
* **Relative** to the ratings-only walk the gain is roughly 5–7 % in every group, so there is no sign that content helps sparse users in particular. In Q1 the gain is not clearly above zero.
* Against **both** representations alone the hybrid wins only for the most active users in precision@10 (and only narrowly against item-based CF). It is far ahead of content-only everywhere; against item-based CF the other differences are not clear.
""")

md(r"""
## 13. Which items does the hybrid win on, and how much do tags matter?

**A. Items. Expectation (written before this breakdown was first run):** the hybrid finds more of the hidden liked films than either representation alone for films with **few** training ratings, and not for popular films. For each user and each band of film popularity we measure the share of the user's hidden liked films in that band that reach the top 10 of the full ranking. (The cold-start result for films with *no* ratings, §7, was already known; here it only gets paired intervals.)

**B. Tags.** The film text uses all tags, including tags a user attached to a film whose rating is hidden. Warm splits: those tags are removed. Cold start: *all* tags of the cold films are removed. Films are re-embedded; hyper-parameters stay as tuned.

All numbers here are averaged per user over the 3 splits, so overall means differ slightly from §6 (which averages over splits). Intervals are 95 % bootstrap intervals over users, not corrected for multiple comparisons.
""")

code(r"""
import extra_checks as XC
ex = XC.run(); XC.save(ex)
ci = lambda d, f="{:+.3f}": "%s [%s, %s]" % (f.format(d["mean"]), f.format(d["ci"][0]), f.format(d["ci"][1]))

def versus(block):                      # every method against the hybrid, precision and recall
    rows = {}
    for n in block["p"]["mean"]:
        rows[n] = {"P@10": "%.3f" % block["p"]["mean"][n], "hybrid minus it (P)": "" if n == XC.HYB else ci(block["p"]["diff"][n]),
                   "R@10": "%.3f" % block["r"]["mean"][n], "hybrid minus it (R)": "" if n == XC.HYB else ci(block["r"]["diff"][n])}
    return pd.DataFrame(rows).T

for name, key in [("overall_diff", "overall"), ("cold_diff", "cold")]:
    t = versus(ex[key]); print(key, "- verdict vs both alone:", {m: ex[key][m]["verdict"] for m in "pr"}); display(t)
    open(f"report/tables/{name}.tex", "w").write(t.to_latex(escape=True, column_format="lcccc"))
""")

code(r"""
BAND = {"0": "no ratings", "1-9": "1-9 ratings", "10-49": "10-49 ratings", "50+": "50+ ratings"}
COLS = [("Popularity", "Popularity"), (XC.ICF, "Item CF"), (XC.WALK, "Walk"), (XC.CONTENT, "Content"), (XC.HYB, "Hybrid")]
it = pd.DataFrame([{"film in training": BAND[G["bin"]], "hidden liked": G["hidden_liked"],
                    **{lab: "%.4f" % G["recall"][n] for n, lab in COLS}} for G in ex["items"]])
iv = pd.DataFrame([{"film in training": BAND[G["bin"]], "hybrid - item CF": ci(G["diff"][XC.ICF], "{:+.4f}"),
                    "hybrid - content": ci(G["diff"][XC.CONTENT], "{:+.4f}"), "vs both alone": G["verdict"]} for G in ex["items"]])
hits = pd.DataFrame([{"film in training": BAND[G["bin"]], **{lab: G["hits"][n] for n, lab in COLS}} for G in ex["items"]])
print("recall@10 by film popularity (full ranking)"); display(it); display(iv)
print("number of hidden liked films found (3 splits together)"); display(hits)
open("report/tables/items.tex", "w").write(it.to_latex(index=False, escape=True, column_format="lc" + "c"*5))
open("report/tables/items_diff.tex", "w").write(iv.to_latex(index=False, escape=True, column_format="lccc"))

fig, ax = plt.subplots(1, 4, figsize=(12, 3.0))
for a, G in zip(ax, ex["items"]):
    a.bar(range(len(COLS)), [G["recall"][n] for n, _ in COLS], color=[COL[n] for n, _ in COLS])
    a.set_xticks(range(len(COLS))); a.set_xticklabels([l for _, l in COLS], rotation=60, ha="right", fontsize=8)
    a.set_title(BAND[G["bin"]] + " (own scale)", fontsize=9)
ax[0].set_ylabel("recall@10"); plt.tight_layout(); savefig("fig_items"); plt.show()
""")

code(r"""
rows = []
for setting, lab in [("warm", "rated films"), ("cold", "cold films")]:
    for m, ml in [("p", "P@10"), ("r", "R@10")]:
        v = ex["tags"][setting][m]; a = v["mean"]
        rows.append({"setting": f"{lab}, {ml}", "content: all tags": "%.3f" % a["content"], "content: removed": "%.3f" % a["content_clean"],
                     "hybrid: all tags": "%.3f" % a["hybrid"], "hybrid: removed": "%.3f" % a["hybrid_clean"],
                     "hybrid change": ci(v["hybrid_change"])})
tg = pd.DataFrame(rows); display(tg)
open("report/tables/tags.tex", "w").write(tg.to_latex(index=False, escape=True, column_format="lccccc"))
display(pd.DataFrame(ex["removed"]))
for setting, D in ex["tags"].items():
    for m, v in D.items():
        for k in v:
            if k != "mean": print(f"{setting} {m}@10 {k:36s} {ci(v[k], '{:+.4f}')}")
""")

md(r"""
**Answers.**

* **Items: the expectation is not supported.** For films with 1–9 ratings every method finds almost nothing and there is no clear difference. For 10–49 ratings item-based CF finds clearly more than the hybrid. The hybrid beats both representations alone for films with **50 or more** ratings.
* **Films with no ratings** are never found by the hybrid in the full ranking (they compete with rated films). Its cold-start advantage (clear over every method, paired) applies when unrated films are ranked **among themselves**, as on a "new releases" shelf.
* **Tags:** removing the tags of hidden ratings changes the hybrid very little (interval includes zero), and it still beats the ratings-only walk. Removing all tags of cold films leaves the hybrid unchanged; content-only improves, but stays below the hybrid.
""")

md(r"""
## 14. Network analysis

Course measures on the three graphs: **ratings** (users–films), **content** (film–film k-NN) and **hybrid** (both; for these undirected measures content edges carry a share λ = 0.1 of the film-side weight). Descriptive measures use all ratings; the last experiment thins the training ratings of the 3 splits.
""")

code(r"""
import network_analysis as NA
net = NA.run(); NA.save(net)
GN = ["ratings", "content", "hybrid"]; GC = {"ratings": "#ff7f0e", "content": "#2ca02c", "hybrid": "#d62728"}
B, PA, SP = net["basics"], net["paths"], net["spectrum"]
bt = pd.DataFrame({n: {"nodes": f"{B[n]['nodes']:,}", "edges": f"{B[n]['edges']:,}", "density": "%.4f" % B[n]["density"],
                       "median degree": "%.0f" % B[n]["median_degree"], "max degree": B[n]["max_degree"],
                       "components": B[n]["components"], "average path length": "%.2f" % PA[n]["average"],
                       "diameter": PA[n]["diameter"], "spectral gap": "%.3f" % SP[n]["gap"]} for n in GN})
display(bt); open("report/tables/network_basics.tex", "w").write(bt.to_latex(escape=True, column_format="lccc"))
print(net["degrees"]); print("clustering", net["clustering"]); print("degree assortativity", net["assortativity"])
""")

code(r"""
CE = net["centrality"]
print("Spearman(PageRank, number of ratings) on the rating graph: %.3f" % CE["spearman_pagerank_degree"])
print("Spearman(content betweenness, number of ratings): %.3f" % CE["spearman_content_betweenness_popularity"])
rows = []
for i in range(5):
    r = {}
    for key, lab in [("top_pagerank", "PageRank (ratings)"), ("top_content_betweenness", "betweenness (content)")]:
        v = CE[key][i]; r[lab] = f"{v['film']} [{v['ratings']}]"
    rows.append(r)
ct = pd.DataFrame(rows); display(ct)
open("report/tables/centrality.tex", "w").write(ct.to_latex(index=False, escape=True, column_format="ll"))
print("user projection:", {k: v for k, v in net["users"].items() if k != "smallest"})
sf = pd.DataFrame([{"training ratings kept": "{:.0%}".format(d["kept"]), "item CF": "%.3f" % d["item_cf"], "walk": "%.3f" % d["walk"],
                    "hybrid": "%.3f" % d["hybrid"], "hybrid - walk": "%+.4f" % (d["hybrid"] - d["walk"]),
                    "relative": "{:+.1%}".format((d["hybrid"] - d["walk"]) / d["walk"])} for d in net["sparsify"]])
display(sf); open("report/tables/sparsify.tex", "w").write(sf.to_latex(index=False, escape=True, column_format="lccccc"))
print("gain in each split:", [np.round(d["gain_by_split"], 4).tolist() for d in net["sparsify"]])
""")

code(r"""
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
_, Cm, W = NA.graphs(R, E, nU, nI)
for lab, d, col in [("users (ratings)", np.diff(W["ratings"].indptr)[:nU], "#1f77b4"), ("films (ratings)", np.diff(W["ratings"].indptr)[nU:], "#ff7f0e"),
                    ("films (content)", np.diff(Cm.indptr), "#2ca02c")]:
    d = np.sort(d[d > 0]); ax[0, 0].loglog(d, 1 - np.arange(len(d)) / len(d), label=lab, color=col)
ax[0, 0].set_title("degree distribution: P(degree >= d)"); ax[0, 0].set_xlabel("degree d"); ax[0, 0].legend(fontsize=8)
for n in GN:
    ax[0, 1].plot(range(1, len(SP[n]["smallest"]) + 1), SP[n]["smallest"], "o-", ms=3, label=n, color=GC[n])
ax[0, 1].plot(range(1, 13), net["users"]["smallest"], "s--", ms=3, label="user projection", color="#9467bd")
ax[0, 1].set_title("smallest eigenvalues of the normalised Laplacian"); ax[0, 1].set_xlabel("index"); ax[0, 1].legend(fontsize=8)
for n in GN:
    v = net["removal"][n]
    ax[1, 0].plot(v["fractions"], v["hubs"], "o-", color=GC[n], label=n + ", highest degree first")
    ax[1, 0].plot(v["fractions"], v["random"], "x:", color=GC[n], label=n + ", random")
ax[1, 0].set_title("robustness: giant component after removing nodes"); ax[1, 0].set_xlabel("fraction of nodes removed"); ax[1, 0].legend(fontsize=7)
k = [d["kept"] for d in net["sparsify"]]
for key, lab, col in [("item_cf", "Item-based CF", "#1f77b4"), ("walk", "RWR (ratings only)", "#ff7f0e"), ("hybrid", "Hybrid RWR", "#d62728")]:
    ax[1, 1].plot(k, [d[key] for d in net["sparsify"]], "o-", label=lab, color=col)
ax[1, 1].invert_xaxis(); ax[1, 1].set_title("precision@10 as training ratings are thinned"); ax[1, 1].set_xlabel("fraction of training ratings kept"); ax[1, 1].legend(fontsize=8)
plt.tight_layout(); savefig("fig_network"); plt.show()
""")

md(r"""
**What the measures say.** Content edges connect the films that have no ratings and shorten paths (hybrid diameter 4 against 6). PageRank on the rating graph follows popularity closely. The rating graph falls apart when its hubs are removed; the graphs with content edges do not. The most between content films are obscure ones with very short titles, which points to a weakness of the text. Thinning the ratings hurts item-based CF far more than either walk, and content adds only a small amount at every density.
""")

md(r"""
## 15. Summary of findings

The numbers are in the tables above and in the report (`report/report.pdf`); the discussion there answers each of the brief's investigation questions. Reproduce everything with: `python3 build/make_full_nb.py` then execute this notebook (cached seed results are in `results/`).

**Citations.** Linden, Smith & York (2003); Fouss, Pirotte, Renders & Saerens (2007); Harper & Konstan (2015); Page, Brin, Motwani & Winograd (1999); Reimers & Gurevych (2019); Blondel et al. (2008) for Louvain; Hagberg et al. (2008) for NetworkX.
""")

nb.cells = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "hybrid_recommender.ipynb")
print("written")
