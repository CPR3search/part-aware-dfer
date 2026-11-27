import json, sys
from pathlib import Path
import numpy as np, torch
from partaware.paths import WS

from partaware.training.matched import levers as RL

ARMS = ("attnpool", "setsplit_gated", "setsplit_nospace")


def main():
    out = {"loss": "ce", "corpora": {}}
    for corpus in ("MAFW", "DFEW"):
        res = {a: {"uar": [], "war": [], "split": [], "seed": []} for a in ARMS}
        for split_id, seeds, data, n, budget in RL.splits(corpus, ""):
            xtr, ytr, xte, yte = data["region"]
            y = yte.cpu().numpy()
            for seed in seeds:
                for arm in ARMS:
                    h = RL.train(arm, xtr, ytr, budget, seed, n, "ce", seed, "cuda")
                    with torch.no_grad():
                        p = h(xte.float()).argmax(1).cpu().numpy()
                    r = res[arm]
                    r["uar"].append(RL.uar(y, p, n)), r["war"].append(100 * float((p == y).mean()))
                    r["split"].append(split_id), r["seed"].append(seed)
        out["corpora"][corpus] = res
        print(corpus, {a: round(float(np.mean(r["uar"])), 2) for a, r in res.items()}, flush=True)
        (WS / "analysis" / "controls_ce.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
