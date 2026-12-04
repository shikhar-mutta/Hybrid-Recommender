"""Network analysis of the graphs behind the recommender  (run from the project root).

Descriptive measures use ALL ratings; the sparsification experiment uses the 3 train/test
splits of the main experiment.  Writes results/network_analysis.json.
"""
import os, sys, json, pickle
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd, scipy.sparse as sp, networkx as nx
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score as nmi
import hybrid_rec as H

LAM = 0.1
REMOVE = [0.0, 0.01, 0.05, 0.10, 0.20, 0.30]
KEEP = [1.0, 0.75, 0.5, 0.25]


def graphs(R, E, nU, nI, k=20):
    """Symmetric weighted adjacency of the rating, content and hybrid graphs."""
    A = sp.csr_matrix((R.rating.values.astype(float), (R.u, R.i)), shape=(nU, nI))
    C = H.knn_graph(E, k).astype(float)
    W_r = sp.bmat([[None, A], [A.T, sp.csr_matrix((nI, nI))]], format="csr")
    # undirected stand-in for the hybrid walk: content edges carry the share LAM of all film-side weight
    alpha = LAM / (1 - LAM) * A.sum() / C.sum()
    W_h = sp.bmat([[None, A], [A.T, alpha * C]], format="csr")
    return A, C, {"ratings": W_r, "content": C, "hybrid": W_h}


def giant(W):
    n, lab = connected_components(W, directed=False)
    sizes = np.bincount(lab)
    return n, np.where(lab == sizes.argmax())[0], sizes


def basics(W):
    n, g, sizes = giant(W)
    N, m = W.shape[0], W.nnz // 2
    d = np.diff(W.indptr)
    return dict(nodes=N, edges=int(m), density=2 * m / (N * (N - 1)), mean_degree=float(d.mean()),
                median_degree=float(np.median(d)), max_degree=int(d.max()), components=int(n),
                isolated=int((d == 0).sum()), giant=int(len(g)))


def paths(W, chunk=500):
    """Exact hop distances inside the giant component (all sources)."""
    _, g, _ = giant(W)
    B = (W[g][:, g] > 0).astype(np.int8)
    hist = np.zeros(200, np.int64)
    for s in range(0, len(g), chunk):
        D = dijkstra(B, directed=False, unweighted=True, indices=np.arange(s, min(s + chunk, len(g))))
        hist += np.bincount(D.astype(np.int64).ravel(), minlength=200)[:200]
    hist[0] = 0                                           # drop each node's distance to itself
    d = np.arange(200)
    cdf = np.cumsum(hist) / hist.sum()
    return dict(giant=int(len(g)), average=float((d * hist).sum() / hist.sum()), diameter=int(d[hist > 0].max()),
                median=int(np.searchsorted(cdf, 0.5)), p90=int(np.searchsorted(cdf, 0.9)))


def spectrum(W, k=12):
    """Smallest eigenvalues of the normalised Laplacian of the giant component."""
    _, g, _ = giant(W)
    S = W[g][:, g]
    d = np.asarray(S.sum(1)).ravel()
    Dh = sp.diags(1 / np.sqrt(d))
    mu, V = eigsh(Dh @ S @ Dh, k=k, which="LA", v0=np.ones(len(g)), tol=1e-10)
    o = np.argsort(-mu)
    return 1 - mu[o], V[:, o], g


def removal(W, frac, order):
    """Share of the REMAINING nodes in the largest component after deleting `frac` of the nodes."""
    N = W.shape[0]
    keep = np.ones(N, bool)
    keep[order[: int(round(frac * N))]] = False
    ix = np.where(keep)[0]
    _, g, _ = giant(W[ix][:, ix])
    return len(g) / len(ix)


def nxg(W):
    return nx.from_scipy_sparse_array((W > 0).astype(np.int8))


def run(log=print):
    R, M, T = H.load_data()
    nU, nI = int(R.u.max()) + 1, len(M)
    E = np.load("results/emb.npy")
    A, C, G = graphs(R, E, nU, nI)
    title = M.title.values
    out = {"lam": LAM}

    out["basics"] = {n: basics(W) for n, W in G.items()}
    pop = np.diff(A.tocsc().indptr)
    act = np.diff(A.indptr)
    srt = np.sort(pop)[::-1]
    out["degrees"] = dict(user_min=int(act.min()), user_median=float(np.median(act)), user_max=int(act.max()),
                          film_median=float(np.median(pop)), film_max=int(pop.max()),
                          top10_share=float(srt[: int(np.ceil(0.1 * (pop > 0).sum()))].sum() / pop.sum()))
    log("basics done")

    out["paths"] = {n: paths(W) for n, W in G.items()}
    log("paths done")

    # clustering and mixing (the rating graph is bipartite: no triangles by construction)
    Gc = nxg(C)
    Cn = nx.double_edge_swap(Gc.copy(), nswap=2 * Gc.number_of_edges(), max_tries=40 * Gc.number_of_edges(), seed=0)
    out["clustering"] = dict(content=float(nx.average_clustering(Gc)), degree_preserving_random=float(nx.average_clustering(Cn)))
    Gr = nxg(G["ratings"])
    Gr.remove_nodes_from(list(nx.isolates(Gr)))
    out["assortativity"] = dict(ratings=float(nx.degree_assortativity_coefficient(Gr)),
                                content=float(nx.degree_assortativity_coefficient(Gc)))
    log("clustering done")

    # centrality of films
    pr_r = np.array(list(nx.pagerank(nx.from_scipy_sparse_array(G["ratings"]), alpha=0.85, tol=1e-10).values()))[nU:]
    deg_c = np.diff(C.indptr)
    bt_c = np.array(list(nx.betweenness_centrality(Gc, k=1000, seed=0).values()))
    rated = pop > 0
    top = lambda v: [dict(film=str(title[i]), value=float(v[i]), ratings=int(pop[i])) for i in np.argsort(-v)[:5]]
    out["centrality"] = dict(
        spearman_pagerank_degree=float(spearmanr(pr_r[rated], pop[rated]).statistic),
        spearman_content_betweenness_popularity=float(spearmanr(bt_c, pop).statistic),
        top_pagerank=top(pr_r), top_content_degree=top(deg_c.astype(float)), top_content_betweenness=top(bt_c))
    log("centrality done")

    # Laplacian spectrum
    out["spectrum"] = {}
    for n, W in G.items():
        ev, _, g = spectrum(W)
        out["spectrum"][n] = dict(smallest=[float(x) for x in ev], gap=float(ev[1]), giant=int(len(g)))
    P = H.user_projection(R, nU, nI)
    ev, V, g = spectrum(P)
    louv, Q = H.louvain(P)
    nc = len(np.unique(louv))
    X = V[:, :nc] / np.linalg.norm(V[:, :nc], axis=1, keepdims=True)
    spec = KMeans(nc, n_init=20, random_state=0).fit_predict(X)
    gaps = np.diff(ev)
    out["users"] = dict(smallest=[float(x) for x in ev], giant=int(len(g)), louvain_communities=int(nc),
                        modularity=float(Q), largest_eigengap_after=int(np.argmax(gaps[1:]) + 2),
                        nmi_spectral_louvain=float(nmi(louv[g], spec)))
    log("spectrum done")

    # robustness: node removal
    rng = np.random.default_rng(0)
    out["removal"] = {}
    for n, W in G.items():
        d = np.diff(W.indptr)
        hubs = np.argsort(-d, kind="stable")
        rnd = [rng.permutation(W.shape[0]) for _ in range(5)]
        out["removal"][n] = dict(fractions=REMOVE, hubs=[removal(W, f, hubs) for f in REMOVE],
                                 random=[float(np.mean([removal(W, f, o) for o in rnd])) for f in REMOVE])
    log("removal done")

    # robustness of accuracy: thin the training ratings further and compare walk with hybrid
    res = {f: {"walk": [], "hybrid": [], "item_cf": []} for f in KEEP}
    for s in [0, 1, 2]:
        par = pickle.load(open(f"results/seed{s}.pkl", "rb"))["params"]
        te = H.holdout_mask(R, 0.20, np.random.default_rng(s))
        train, test = R[~te], R[te]
        u = np.random.default_rng(100 + s).random(len(train))
        Ck = H.knn_graph(E, par["k"])
        for f in KEEP:
            ctx = H.Ctx(train[u < f], test, nU, nI)
            for name, S in (("walk", H.rwr_scores(ctx, Ck, 0.0, par["c"])),
                            ("hybrid", H.rwr_scores(ctx, Ck, par["lam"], par["c"])),
                            ("item_cf", H.item_cf_scores(ctx))):
                res[f][name].append(float(H.evaluate(S, ctx)["p"]))
        log(f"sparsification split {s} done")
    out["sparsify"] = [dict(kept=f, **{n: float(np.mean(v)) for n, v in res[f].items()},
                            gain_by_split=[h - w for h, w in zip(res[f]["hybrid"], res[f]["walk"])]) for f in KEEP]
    return out


def save(out):
    json.dump(out, open("results/network_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    out = run()
    save(out)
    print(json.dumps(out, indent=1))
