"""Read-only review of exported observations and summaries. Python 3.9+ standard library."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
STUDIES = [
    ("soma_CG_paired_20261226", "G", 120, "probes.csv", "seed_votes.csv"),
    ("soma_Cplus_20261226", "Cplus", 30, "samples.csv", "seeds.csv"),
]
METHODS = ("ema", "periodic", "random")


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(x, y):
    assert math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-9), (x, y)


def manifest():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, rel = line.split("  ", 1)
        p = ROOT / rel
        assert ROOT in p.resolve().parents and rel not in paths and digest(p) == sha, rel
        paths.add(rel)
    print(f"Verified {len(paths)} published files")
    records = list(table(ROOT / "checkpoints.csv"))
    hashes = {r["relative_path"]: r["sha256"] for r in records}
    assert len(hashes) == len(records) == 7647
    return hashes


def check(name, other, expected, samples, seeds, weights):
    base = ROOT / name
    reports = base / "reports"
    plan = read(base / "plan.json")
    training = read(base / "training_lock.json")
    policy = read(base / "policy_lock.json")
    assert training["core"] == policy["core"]
    for rel, sha in {**training["unchanged"], **policy["files"]}.items():
        if rel == "engine/local.json":
            assert sha == read(ROOT / "archive.json")["private_config_sha256"][name]
        else:
            assert digest(base / rel) == sha, rel
    keys = ["plain"] + [f"{w}{g}_{m}" for w,g,m in product(("", "warm_"), ("C",other), METHODS)]
    jobs = set(product(plan["sources"], plan["seeds"], plan["main"]))
    assert len(jobs) == expected
    scores = {}
    for row in table(reports / samples):
        k = (row["source"],int(row["seed"]),row["case"],row["policy"],int(row.get("t") or row["step"]))
        assert k not in scores
        scores[k] = (json.loads(row["tasks"]), float(row.get("ba") or row["BA"]))
    assert len(scores) == 23 * len(keys) * expected
    by_seed = defaultdict(list)
    used = set()
    n_paths = 0
    for path in sorted((base / "runs").glob("*/*/*/result.json")):
        home = path.parent
        r = read(path)
        assert digest(path) == read(home/"audited.json")["sha"]
        job = (r["source"],r["seed"],r["case"])
        jobs.remove(job)
        assert r["edges"] == training["timing"][str(r["seed"])]
        assert set(r["scored"]) == set(r["policies"]) == set(keys)
        for n in (128,600):
            prefix = home.parent / f"prefix{n}"
            meta = read(prefix.with_suffix(".json"))
            rel = prefix.with_suffix(".pt").relative_to(ROOT).as_posix()
            assert weights[rel] == meta["sha"] and meta["core"] == training["core"]
            used.add(rel)
        assert r["prefix"] == meta["state"] and r["initial"] == meta["initial"]
        seals = read(home / "locked_paths.json")
        for arm, record in read(home / "locked_forks.json")["branches"].items():
            for offset, sha in record["files"].items():
                rel = (home / "forks" / f"{arm}_{offset}.pt").relative_to(ROOT).as_posix()
                assert weights[rel] == sha
                used.add(rel)
        points = [u+h-1 for u in r["edges"] for h in plan["horizons"]] + [3000]
        paths = {}
        values = {}
        for k in keys:
            entry = r["policies"][k]
            a = entry["run"]
            assert a in keys and seals[k]["path"] == a
            rel = (home / (a+".pt")).relative_to(ROOT).as_posix()
            assert entry["model_sha"] == weights[rel] == seals[k]["model"]
            used.add(rel)
            if a not in paths:
                f = home / (a+".json")
                paths[a] = (digest(f), read(f))
                rows = paths[a][1]["rows"]
                assert len(rows) == plan["steps"] == 3000
                if k == "plain":
                    orders = [x["order"] for x in rows]
                    assert rows[:600] == meta["rows"]
                assert all(x["t"]==i and x["order"]==orders[i-1] for i,x in enumerate(rows,1))
            sha, raw = paths[a]
            assert seals[k]["sha"] == sha and entry["requests"] == raw["requests"]
            assert entry["updates"] == 3000 + entry["extra"]
            if k.startswith("warm_"):
                assert entry["requests"] == r["policies"][k[5:]]["requests"]
            elif k != "plain":
                rule = k.split("_")[0]
                assert entry["outcomes"] == [e["decision"][rule] for e in raw["events"]]
                assert entry["accepted"] == sum(op != "null" for op in entry["outcomes"])
            sc = r["scored"][k]
            assert [x["t"] for x in sc["samples"]] == points
            vals = []
            for x in sc["samples"]:
                tasks, ba = scores.pop((*job,k,x["t"]))
                assert tasks == x["tasks"] and all(0<=v<=100 for v in tasks.values())
                same(ba, fmean(tasks.values()))
                same(ba, x["mean_ba"])
                vals.append(ba)
            values[k] = fmean(vals[:-1])
            same(values[k], sc["primary"])
            same(vals[-1], sc["final"])
        assert len(paths) == r["unique"]
        n_paths += len(paths)
        for rule in ("C",other):
            assert len({len(r["policies"][f"{rule}_{t}"]["requests"]) for t in METHODS}) == 1
        by_seed[r["dataset"],r["seed"]].append(values)
    assert not jobs and not scores
    assert used == {p for p in weights if p.startswith(name+"/")}
    assert len(by_seed) == 4 * len(plan["seeds"])
    print(f"{name}: {expected} conditions, {n_paths} unique paths, {expected*13*23} scores")
    summary = defaultdict(list)
    for row in table(reports / seeds):
        block = by_seed.pop((row["dataset"],int(row["seed"])))
        assert len(block) == (4 if row["dataset"]=="controlled" else 2)
        v = {k:fmean(x[k] for x in block) for k in keys}
        for k in keys:
            same(v[k],row[k])
        for rule in ("C",other):
            s = [v[f"{rule}_{k}"] for k in METHODS]
            winners = [k for k,x in zip(METHODS,s) if max(s)-x<=1e-9]
            assert row[rule+"_winner"] == (winners[0] if len(winners)==1 else "tie")
            summary[row["dataset"],rule].append(s)
    assert not by_seed
    for (ds,rule),rows in summary.items():
        print(f"  {ds:12s} {rule:6s} EMA-R / periodic / random BA (%)", *(f"{fmean(a):.3f}" for a in zip(*rows)))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O: this check uses assert.")
    checkpoints = manifest()
    for study in STUDIES:
        check(*study, checkpoints)
    print("OK. Checkpoint references checked against the inventory, not against model binaries.")
