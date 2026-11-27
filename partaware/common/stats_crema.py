from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from partaware.paths import WS

from partaware.caching import cache_crema as CC

OUT = WS / "analysis" / "paa"
MODELS = ("maedfer", "vjepa2", "pecore")
ARMS = ("part", "mean_tm", "ep")
K, SEEDS, N = 5, (0, 1, 2), 6
MARGIN = 1.0


def crt(v: np.ndarray, level: float = 0.95) -> dict:
    v = np.asarray(v, float)
    m, var = v.mean(), v.var(ddof=1)
    se = np.sqrt((1 / K + 1 / (K - 1)) * var)
    t = m / se if se > 0 else np.inf * np.sign(m)
    p = float(2 * stats.t.sf(abs(t), K - 1))
    q = stats.t.ppf(1 - (1 - level) / 2, K - 1)
    return {"mean": float(m), "se": float(se), "t": float(t), "p": p, "lo": float(m - q * se), "hi": float(m + q * se),
            "folds": [float(x) for x in v]}


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    adj, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        adj[k] = run
    return adj


def recall(y, p):
    return np.array([(p[y == c] == c).mean() * 100 if (y == c).any() else np.nan for c in range(N)])


def main() -> None:
    freeze = json.loads((OUT / "crema_freeze.json").read_text())["provenance"]
    R, P = {}, {}
    for m in MODELS:
        f = OUT / f"crema_{m}.json"
        if not f.exists():
            raise SystemExit(f"missing {f.name}: family inconclusive, no partial analysis")
        d = json.loads(f.read_text())
        if d["provenance"] != freeze:
            raise SystemExit(f"{f.name} provenance differs from the freeze record")
        for a in ARMS:
            r = d["results"][a]
            if sorted(zip(r["split"], r["seed"])) != [(k, s) for k in range(K) for s in SEEDS]:
                raise SystemExit(f"{f.name} {a}: incomplete fold x seed grid")
            assert np.isfinite(r["uar"]).all()
        R[m], P[m] = d, np.load(OUT / "preds_crema" / f"{m}.npz")

    def cell(m, a, metric):
        r = R[m]["results"][a]
        out = np.zeros(K)
        for k in range(K):
            out[k] = np.mean([v for v, sp in zip(r[metric], r["split"]) if sp == k])
        return out

    res = {"provenance": freeze}

    res["absolute"] = {m: {a: {mt: {"mean": float(cell(m, a, mt).mean()), "folds": cell(m, a, mt).tolist()}
                               for mt in ("uar", "war")} for a in ARMS} for m in MODELS}
    ys = np.concatenate([P["vjepa2"][f"y__split{k}"] for k in range(K)])
    freq = np.bincount(ys, minlength=N) / len(ys)
    res["reference_rows"] = {"chance_uar": 100 / N, "majority_uar": 100 / N, "majority_war": float(100 * freq.max()),
                             "chance_war": float(100 * (freq ** 2).sum())}

    dm = np.mean([cell(m, "part", "uar") - cell(m, "mean_tm", "uar") for m in MODELS], 0)
    prim = crt(dm)
    prim["ci90"] = [crt(dm, 0.90)["lo"], crt(dm, 0.90)["hi"]]
    if prim["hi"] < 0:
        rule, reading = 1, "evidence against transfer of the gain to CREMA-D"
    elif prim["lo"] > 0 and prim["mean"] >= MARGIN:
        rule, reading = 2, "independent confirmation on unseen actors (posed data)"
    elif prim["lo"] > 0:
        rule, reading = 3, "small confirmed gain"
    elif prim["ci90"][0] > -MARGIN and prim["ci90"][1] < MARGIN:
        rule, reading = 4, "practically equivalent within 1 point"
    else:
        rule, reading = 5, "inconclusive; the general claim is narrowed to MAFW and DFEW"
    prim.update(rule=rule, reading=reading)
    res["primary"] = prim

    S = {}
    for m in MODELS:
        for b in ("mean_tm", "ep"):
            S[f"{m}: part - {b}"] = crt(cell(m, "part", "uar") - cell(m, b, "uar"))
    adj = holm({k: v["p"] for k, v in S.items()})
    for k in S:
        S[k]["p_holm"] = adj[k]
        S[k]["reliable"] = adj[k] <= 0.05
    res["family_S"] = S
    res["noninferiority_vs_ep"] = {m: {"lo95": S[f"{m}: part - ep"]["lo"],
                                       "not_worse_by_1": S[f"{m}: part - ep"]["lo"] > -MARGIN} for m in MODELS}

    res["war_diff"] = {m: {b: crt(cell(m, "part", "war") - cell(m, b, "war")) for b in ("mean_tm", "ep")} for m in MODELS}

    pc, actor_d = {}, {}
    for m in MODELS:
        z = P[m]
        rc = {a: np.zeros((K, len(SEEDS), N)) for a in ARMS}
        for k in range(K):
            y = z[f"y__split{k}"]
            ids = z[f"ids__split{k}"]
            act = np.array([CC.actor_of(str(c)) for c in ids])
            for si, s in enumerate(SEEDS):
                pr = {a: z[f"{a}__split{k}__s{s}"].argmax(1) for a in ARMS}
                for a in ARMS:
                    rc[a][k, si] = recall(y, pr[a])
                for u in np.unique(act):
                    w = act == u
                    dd = np.nanmean(recall(y[w], pr["part"][w])) - np.nanmean(recall(y[w], pr["mean_tm"][w]))
                    actor_d.setdefault(int(u), {}).setdefault(m, []).append(dd)
        pc[m] = {b: {CC.CLASSES[c]: crt((rc["part"] - rc[b]).mean(1)[:, c]) for c in range(N)} for b in ("mean_tm", "ep")}
    res["per_class_recall_diff"] = pc
    acts = sorted(actor_d)
    av = np.array([np.mean([np.mean(actor_d[u][m]) for m in MODELS]) for u in acts])
    rng = np.random.default_rng(2027)
    boot = np.array([av[rng.integers(0, len(av), len(av))].mean() for _ in range(10000)])
    res["per_actor"] = {"n_actors": len(acts), "mean": float(av.mean()), "lo": float(np.percentile(boot, 2.5)),
                        "hi": float(np.percentile(boot, 97.5)), "share_positive": float((av > 0).mean()),
                        "per_encoder_mean": {m: float(np.mean([np.mean(actor_d[u][m]) for u in acts])) for m in MODELS}}

    CC.write_json(OUT / "stats_crema.json", res)
    print("absolute UAR:", {m: {a: round(res["absolute"][m][a]["uar"]["mean"], 2) for a in ARMS} for m in MODELS})
    print(f"PRIMARY D_mean {prim['mean']:+.2f} [95% {prim['lo']:+.2f}, {prim['hi']:+.2f}] p={prim['p']:.4f} "
          f"90% [{prim['ci90'][0]:+.2f}, {prim['ci90'][1]:+.2f}] -> rule {rule}: {reading}")
    for k, v in S.items():
        print(f"  {k:24s} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] p={v['p']:.4f} holm={v['p_holm']:.4f}"
              f"{' reliable' if v['reliable'] else ''}")
    print("non-inferiority vs EP:", res["noninferiority_vs_ep"])
    print("per-actor:", res["per_actor"])


if __name__ == "__main__":
    main()
