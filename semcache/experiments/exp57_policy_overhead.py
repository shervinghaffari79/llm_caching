"""
Experiment 57 -- runtime and storage overhead of ReuseGate against conventional policies.

Question (reviewer 4, round 3): what does ReuseGate cost in time and memory, and how does it scale, compared with
conventional cache admission policies?

Design, fixed before the timed run:
  Policies    LRU, LFU, W-TinyLFU, ReuseGate. All four use the efficient data structures of `policies_fast.py`, because
              the scan-based versions used for the hit-quality tables would overstate the cost of the conventional ones.
  verify      The efficient versions must evict the same entry as the versions behind the published tables, request by
              request, and the features computed online must equal those the classifier was trained on.
  components  Time of each step of ReuseGate for one missed request (text and term features, neighbourhood counts,
              projection, classifier, value heap), on one CPU thread and with the neighbourhood counts on the GPU.
  capacity    Policy bookkeeping per request at C = 1,000, 10,000 and 50,000 entries, and the largest memory of its state. The
              whole search log (150,000 queries) is served in its order from an empty cache by C1 at threshold 0.91, and requests
              are timed once the cache is full. The value of a query is the one predicted in the rotation in which its block is
              the evaluation part, so no value comes from a model or a reference that contains the query.
  reference   Neighbourhood counts against R = 0 to 100,000 reference queries plus a history of 10,000 requests.
  replay      Mean policy time per request on an evaluation window of the search log at C = 1,000 and 4,000.
  context     Bi-encoder and exact vector search on the same machine; classifier fitting time and model size.
Layout: rotation 3 of the paper (reference rows 0-49,999, tuning 50,000-99,999, evaluation 100,000-149,999).
Timings are wall clock, batch size 1. Every result is written as soon as it is available.

Amendment (24 Dec 2026): the first version of the capacity sweep used generated request sequences, and the reference sweep had
a point at 1,000,000 random vectors. Both were replaced so that every measurement uses real queries. The `capacity` entry and the
1,000,000 entry of exp57_policy_overhead_l4_run{1,2}.json are superseded; the capacity results are in
exp57_capacity_log_l4_run{1,2}.json (--capacity-only).

Run: python -m semcache.experiments.exp57_policy_overhead --out OUT.json [--smoke] [--capacity-only CACHE.npz]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import time
import tracemalloc
from collections import Counter

import numpy as np

from ..policies_fast import FAST

RADII = (0.7, 0.8, 0.895)
N_PC, HISTORY = 16, 10_000
WORD = re.compile(r"[a-z0-9]+")
WEB = (".com", "www", "http", ".org", ".net")
LGB = dict(objective="binary", learning_rate=0.05, n_estimators=300, num_leaves=31, min_child_samples=50, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1, deterministic=True, force_row_wise=True)
now = time.perf_counter


def words(q):
    return WORD.findall(q.lower())


def stats(x_s, scale=1e3):
    x = np.asarray(x_s) * scale
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "n": int(len(x))}


# ------------------------------------------------------------------ online ReuseGate features
class Reference:
    """Statistics of the reference traffic (same definitions as exp36.Ref)."""

    def __init__(self, queries, X):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        d = X.shape[1]
        self.df = Counter(w for q in queries for w in set(words(q)))
        if len(X):
            self.mu = self.X.mean(0)
            _, _, vt = np.linalg.svd(self.X[::max(1, len(X) // 10_000)] - self.mu, full_matrices=False)
            self.pc = vt[:N_PC]
        else:
            self.mu, self.pc = np.zeros(d, np.float32), np.zeros((N_PC, d), np.float32)


class OnlineFeatures:
    """The 34 features of a request computed when it arrives, from the reference and the requests before it."""

    def __init__(self, ref: Reference, dim: int, device: str = "cpu", history: int = HISTORY):
        self.ref, self.device, self.H = ref, device, history
        self.seen: Counter = Counter()
        self.n = 0
        if device == "cpu":
            self.hist = np.zeros((history, dim), np.float32)
        else:
            import torch
            self.torch = torch
            self.hist = torch.zeros((history, dim), device=device)
            self.R = torch.from_numpy(ref.X).to(device)
            self.rad = torch.tensor(RADII, device=device)

    def lexical(self, q):
        ref, w = self.ref, words(q)
        df = [ref.df.get(t, 0) for t in w]
        lg = np.log1p(df).tolist() if w else [0.0]
        wc = [self.seen.get(t, 0) for t in w] or [0]
        ql = q.lower()
        return [len(q), len(w), sum(c.isdigit() for c in q), int(any(t in ql for t in WEB)), sum(lg) / len(lg), min(lg), max(lg),
                sum(x == 0 for x in df) / len(w) if w else 1.0, max(wc), sum(wc) / len(wc)]

    def neighbours(self, v):
        m = min(self.n, self.H)
        if self.device == "cpu":
            out = []
            for M, empty in ((self.ref.X, 0.0), (self.hist[:m], -1.0)):
                if len(M):
                    s = M @ v
                    out += [int(np.count_nonzero(s >= r)) for r in RADII] + [float(s.max())]
                else:
                    out += [0, 0, 0, empty]
            return out
        t = self.torch
        g = t.from_numpy(v).to(self.device)
        parts = []
        for M, empty in ((self.R, 0.0), (self.hist[:m], -1.0)):
            if len(M):
                s = M @ g
                parts.append(t.cat([(s[:, None] >= self.rad).sum(0).float(), s.max()[None]]))
            else:
                parts.append(t.tensor([0.0, 0.0, 0.0, empty], device=self.device))
        return t.cat(parts).tolist()

    def project(self, v):
        return self.ref.pc @ (v - self.ref.mu)

    def row(self, q, v):
        return np.array([self.lexical(q) + self.neighbours(v) + self.project(v).tolist()], dtype=np.float64)

    def remember(self, q, v):
        i = self.n % self.H
        if self.device == "cpu":
            self.hist[i] = v
        else:
            self.hist[i] = self.torch.from_numpy(v).to(self.device)
        self.n += 1
        self.seen.update(set(words(q)))


def offline_features(queries, X, ref, torch, device):
    """Features of a whole window in matrix form, as used for training in exp36; also the label-free target."""
    T, R = torch.from_numpy(X).to(device), torch.from_numpy(ref.X).to(device)
    n = len(X)
    cols = []
    if len(R):
        a = [[], [], [], []]
        for i in range(0, n, 1000):
            S = T[i:i + 1000] @ R.T
            for k, r in enumerate(RADII):
                a[k].append((S >= r).sum(1))
            a[3].append(S.max(1).values)
        cols += [torch.cat(c).double().cpu().numpy() for c in a]
    else:
        cols += [np.zeros(n)] * 4
    S = T @ T.T
    past = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=-1)
    cols += [((S >= r) & past).sum(1).double().cpu().numpy() for r in RADII]
    cols.append(S.masked_fill(~past, -1.0).max(1).values.double().cpu().numpy())
    y = ((S >= RADII[2]) & past.T).any(1).cpu().numpy().astype(int)
    f = OnlineFeatures(ref, X.shape[1])
    lex = []
    for q in queries:
        lex.append(f.lexical(q))
        f.seen.update(set(words(q)))
    P = (X - ref.mu) @ ref.pc.T
    return np.column_stack([np.array(lex, dtype=np.float64), np.column_stack(cols), P]), y


# ------------------------------------------------------------------ verification
class _E:
    def __init__(self, eid):
        self.eid = eid


def replay(queries, X, topics, cap, tau, policy, values=None, reference_policy=None):
    """Serve a window with C1 at threshold tau. With `reference_policy` (a class instance of the published code) every victim
    of both versions is compared and the run follows the published one."""
    M = np.zeros((cap + 1, X.shape[1]), np.float32)
    slot, ids, n = {}, [], 0
    correct = false = same = evictions = 0
    eid = 0
    topic = {}
    first_diff = None
    for t in range(len(X)):
        v = X[t]
        key = " ".join(queries[t].lower().split())
        policy.on_query(key)
        if reference_policy is not None:
            reference_policy.on_query(v)
        hit = None
        if n:
            s = M[:n] @ v
            j = int(s.argmax())
            if s[j] >= tau:
                hit = ids[j]
        if hit is not None:
            correct += topic[hit] == topics[t]
            false += topic[hit] != topics[t]
            policy.on_hit(hit)
            if reference_policy is not None:
                reference_policy.on_hit(_E(hit), v)
            continue
        M[n] = v
        ids.append(eid)
        slot[eid], topic[eid] = n, topics[t]
        n += 1
        policy.on_insert(eid, key, None if values is None else values[t])
        if reference_policy is not None:
            reference_policy.on_insert(_E(eid), v)
        eid += 1
        if n > cap:
            x = policy.victim()
            evictions += 1
            if reference_policy is not None:
                y = reference_policy.choose_victim(None, None)
                reference_policy.on_evict(y)
                if x != y:
                    return {"identical": False, "first_difference": {"request": t, "eviction": evictions, "fast": x, "published": y}}
                same += 1
            i = slot.pop(x)
            topic.pop(x)
            n -= 1
            if i != n:
                M[i], ids[i] = M[n], ids[n]
                slot[ids[i]] = i
            ids.pop()
    N = len(X)
    return {"identical": None if reference_policy is None else same == evictions, "evictions": evictions,
            "correct_hit_ratio_pct": 100 * correct / N, "false_hit_rate_pct": 100 * false / N}


def published(name, cap, tau, values):
    from ..cache import LFUPolicy, LRUPolicy, WindowSemanticDemandPolicy
    if name == "LRU":
        return LRUPolicy()
    if name == "LFU":
        return LFUPolicy()
    if name == "W-TinyLFU":
        h = 2 * cap
        return WindowSemanticDemandPolicy(capacity=cap, window_frac=0.3, radius=0.9999, half_life=h, history=int(min(4 * h, 16 * cap)))
    from .exp35_selfsupervised_risk import LearnedValue
    return LearnedValue(values, 4 * cap)


def verify(queries, X, topics, values, caps, tau):
    out = {}
    for cap in caps:
        for name, cls in FAST.items():
            t0 = now()
            r = replay(queries, X, topics, cap, tau, cls(cap), values, published(name, cap, tau, values))
            out[f"{name}|C={cap}|tau={tau}"] = r
            print(f"    verify {name:10s} C={cap:5d}: {r}  [{now() - t0:.0f}s]", flush=True)
    return out


# ------------------------------------------------------------------ timings
def earlier_neighbours(X, tau, torch, device, block=1000):
    """For every request, the earlier requests within cosine tau, most similar first. The exact nearest cached entry at or
    above tau is the first of them that is still cached, so a replay needs no search of its own."""
    T = torch.from_numpy(X).to(device)
    out = []
    for a in range(0, len(X), block):
        S = T[a:a + block] @ T[:a + block].T
        S = torch.where(torch.arange(S.shape[1], device=device)[None, :] < torch.arange(a, a + len(S), device=device)[:, None], S, -1.0)
        q, c = torch.nonzero(S >= tau, as_tuple=True)
        v = S[q, c]
        o = torch.argsort(v, descending=True, stable=True)
        o = o[torch.argsort(q[o], stable=True)]
        q, c = q[o].cpu().numpy(), c[o].cpu().numpy()
        cut = np.searchsorted(q, np.arange(len(S) + 1))
        out += [c[cut[k]:cut[k + 1]].tolist() for k in range(len(S))]
    return out


def serve_log(near, keys, topics, values, policy, cap, start=0, stop=None, timed=False, traced=False):
    """Serve requests start..stop in log order; an entry is identified by the request that inserted it."""
    stop = stop or len(near)
    live, n_live, hits, misses = bytearray(len(near)), 0, [], []      # allocated before tracing, so it is not counted as policy state
    correct = false = 0
    first_full, peak = None, 0
    base = tracemalloc.get_traced_memory()[0] if traced else 0
    for t in range(start, stop):
        hit = next((e for e in near[t] if live[e]), None)
        full = n_live >= cap
        if full and first_full is None:
            first_full = t - start
        key, value, victim = keys[t], values[t], None
        if hit is not None:
            correct += topics[hit] == topics[t]
            false += topics[hit] != topics[t]
            a = now()
            policy.on_query(key)
            policy.on_hit(hit)
            b = now()
        else:
            a = now()
            policy.on_query(key)
            policy.on_insert(t, key, value)
            if full:
                victim = policy.victim()
            b = now()
            live[t] = 1
            n_live += 1
            if victim is not None:
                live[victim] = 0
                n_live -= 1
        if timed and full:
            (misses if hit is None else hits).append(b - a)
        if traced and full and t % 500 == 0:
            peak = max(peak, tracemalloc.get_traced_memory()[0] - base)
    n = stop - start
    return {"hits": hits, "misses": misses, "first_full_request": first_full, "peak_bytes": peak,
            "correct_hit_ratio_pct": 100 * correct / n, "false_hit_rate_pct": 100 * false / n}


def rotation_values(Q, V, torch, device, lgb, block=50_000, window=10_000):
    """Value of every query of the log, predicted in the rotation in which its block is the evaluation part."""
    val, auc = np.zeros(len(Q)), {}
    from sklearn.metrics import roc_auc_score
    for rot, (R, T, E) in {1: (1, 2, 0), 2: (2, 0, 1), 3: (0, 1, 2)}.items():
        part = lambda b: [(s, window) for s in range(b * block, (b + 1) * block, window)]
        ref = Reference(Q[R * block:(R + 1) * block], V[R * block:(R + 1) * block])
        F, Y = zip(*(offline_features(Q[s:s + n], V[s:s + n], ref, torch, device) for s, n in part(T)))
        clf = lgb.LGBMClassifier(**LGB, n_jobs=os.cpu_count()).fit(np.concatenate(F), np.concatenate(Y))
        a = []
        for s, n in part(E):
            Fe, ye = offline_features(Q[s:s + n], V[s:s + n], ref, torch, device)
            val[s:s + n] = clf.booster_.predict(Fe)
            a.append(roc_auc_score(ye, val[s:s + n]))
        auc[rot] = float(np.mean(a))
        print(f"    rotation {rot}: AUC {auc[rot]:.3f}", flush=True)
    return val, auc


def capacity_sweep(caps, near, keys, topics, values):
    out = {}
    for cap in caps:
        for name, cls in FAST.items():
            gc.collect()
            gc.disable()
            r = serve_log(near, keys, topics, values, cls(cap), cap, timed=True)
            gc.enable()
            gc.collect()
            if len(r["misses"]) < 1000 or len(r["hits"]) < 100:
                raise RuntimeError(f"C = {cap} leaves too few timed requests")
            tracemalloc.start()
            m = serve_log(near, keys, topics, values, cls(cap), cap, traced=True)
            tracemalloc.stop()
            assert m["correct_hit_ratio_pct"] == r["correct_hit_ratio_pct"]
            out[f"{name}|C={cap}"] = {"miss_us": stats(r["misses"], 1e6), "hit_us": stats(r["hits"], 1e6), "state_bytes": int(m["peak_bytes"]),
                                      "state_bytes_per_entry": m["peak_bytes"] / cap, "first_full_request": r["first_full_request"],
                                      "timed_requests": len(r["misses"]) + len(r["hits"]),
                                      "correct_hit_ratio_pct": r["correct_hit_ratio_pct"], "false_hit_rate_pct": r["false_hit_rate_pct"]}
            o = out[f"{name}|C={cap}"]
            print(f"    capacity {name:10s} C={cap:6d}: miss {o['miss_us']['mean']:6.2f} us  hit {o['hit_us']['mean']:5.2f} us  state {o['state_bytes'] / 1e6:7.2f} MB  "
                  f"full after {o['first_full_request']}, timed {o['timed_requests']} ({o['hit_us']['n']} hits)", flush=True)
    return out


def neighbour_scan(sizes, dim, X, device, torch, n_time, history=HISTORY, seed=0):
    """Neighbourhood counts of one request against R reference vectors and a full history."""
    rng = np.random.default_rng(seed)
    out = {}
    for R in sizes:
        ref = X[:R]
        rf = Reference.__new__(Reference)
        rf.X, rf.df, rf.mu, rf.pc = np.ascontiguousarray(ref), Counter(), None, None
        f = OnlineFeatures(rf, dim, device, history)
        H = X[-history:]
        if device == "cpu":
            f.hist[:len(H)] = H
        else:
            f.hist[:len(H)] = torch.from_numpy(np.ascontiguousarray(H)).to(device)
        f.n = history
        q = X[rng.integers(0, len(X), n_time + 5)]
        ts = []
        for v in q:
            a = now()
            f.neighbours(v)
            ts.append(now() - a)
        out[str(R)] = {**stats(ts[5:]), "vectors_bytes": int((R + history) * dim * 4)}
        print(f"    scan {device} R={R}: {out[str(R)]['mean']:.3f} ms", flush=True)
        del f, rf, ref
        gc.collect()
    return out


def online_replay(queries, X, topics, cap, tau, name, booster, ref, device):
    """Serve one window with ReuseGate scoring every miss online; returns policy time per request and hit ratios."""
    dim = X.shape[1]
    f = OnlineFeatures(ref, dim, device) if name == "ReuseGate" else None
    p = FAST[name](cap)
    M = np.zeros((cap + 1, dim), np.float32)
    ids, slot, topic, n, eid = [], {}, {}, 0, 0
    correct = false = 0
    th, tm, vals = [], [], []
    for t in range(len(X)):
        q, v = queries[t], X[t]
        hit = None
        if n:
            s = M[:n] @ v
            j = int(s.argmax())
            if s[j] >= tau:
                hit = ids[j]
        if hit is not None:
            correct += topic[hit] == topics[t]
            false += topic[hit] != topics[t]
            a = now()
            p.on_query(q)
            p.on_hit(hit)
            if f is not None:
                f.remember(q, v)
            th.append(now() - a)
            continue
        a = now()
        x = None
        if f is not None:
            x = float(booster.predict(f.row(q, v), num_threads=1)[0])
            f.remember(q, v)
        p.on_query(q)
        p.on_insert(eid, q, x)
        victim = p.victim() if n + 1 > cap else None
        tm.append(now() - a)
        vals.append((t, x))
        M[n] = v
        ids.append(eid)
        slot[eid], topic[eid] = n, topics[t]
        n += 1
        eid += 1
        if victim is not None:
            i = slot.pop(victim)
            topic.pop(victim)
            n -= 1
            if i != n:
                M[i], ids[i] = M[n], ids[n]
                slot[ids[i]] = i
            ids.pop()
    N = len(X)
    return {"per_miss_ms": stats(tm), "per_hit_ms": stats(th) if th else None, "per_request_ms": 1e3 * (sum(tm) + sum(th)) / N,
            "correct_hit_ratio_pct": 100 * correct / N, "false_hit_rate_pct": 100 * false / N}, vals


def main(a):
    import pandas as pd
    out = {"design": __doc__}

    def save():
        with open(a.out + ".tmp", "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        os.replace(a.out + ".tmp", a.out)

    df = pd.read_parquet(a.log)
    Q, G = df["prompt"].astype(str).tolist(), df["id_set"].astype(int).tolist()
    if a.verify_only:
        z = np.load(a.verify_only, allow_pickle=True)
        vec = dict(zip(z["queries"].tolist(), z["vectors"]))
        s, n = 100_000, a.n
        X = np.stack([vec[q] for q in Q[s:s + n]]).astype(np.float32)
        val = np.random.default_rng(0).beta(1, 6, n).tolist()
        out["verify_random_values"] = verify(Q[s:s + n], X, G[s:s + n], val, a.caps, 0.91)
        return save()

    import lightgbm as lgb
    import torch
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    out["machine"] = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "cpu": cpu, "cores": os.cpu_count(),
                      "torch": torch.__version__, "numpy": np.__version__, "lightgbm": lgb.__version__, "python": platform.python_version(),
                      "threads_for_cpu_timings": os.environ.get("OMP_NUM_THREADS")}
    print(out["machine"], flush=True)
    if a.smoke:
        Rn, T, E = 3000, [(3000 + 1500 * i, 1500) for i in range(3)], [(100_000, 1500)]
        need, caps, sizes, n_time, rcaps, tcaps = 12_000, (200,), (0, 1000), 20, (200,), (200,)
        idx = list(range(need)) + list(range(100_000, 101_500))
    else:
        Rn, T, E = 50_000, [(s, 10_000) for s in range(50_000, 100_000, 10_000)], [(s, 10_000) for s in range(100_000, 150_000, 10_000)]
        caps, sizes, n_time = (1000, 10_000, 50_000), (0, 1000, 10_000, 50_000, 100_000), 300
        rcaps, tcaps = (1000, 4000), (250, 1000, 4000)
        idx = list(range(150_000))
    enc = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=dev)
    enc.eval()
    t0 = now()
    V = np.load(a.capacity_only)["V"] if a.capacity_only and os.path.exists(a.capacity_only) else enc.encode([Q[i] for i in idx], batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    pos = {i: k for k, i in enumerate(idx)}
    dim = V.shape[1]
    X_ = lambda s, n: V[pos[s]:pos[s] + n]
    out["encoded"] = {"n": len(idx), "seconds": now() - t0}
    print("encoded", out["encoded"], flush=True)
    ts = []
    for i in range(320):
        q = Q[idx[-1 - i]]
        b = now()
        enc.encode([q], batch_size=1, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        ts.append(now() - b)
    out["bi_encoder_ms"] = stats(ts[20:])
    print("bi-encoder", out["bi_encoder_ms"], flush=True)
    save()

    if not a.smoke:
        print("capacity sweep", flush=True)
        keys = [" ".join(q.lower().split()) for q in Q]
        if a.capacity_only and os.path.exists(a.capacity_only):
            z = np.load(a.capacity_only)
            val, out["rotation_auc"] = z["values"], z["auc"].tolist()
        else:
            val, auc = rotation_values(Q, V, torch, dev, lgb)
            out["rotation_auc"] = list(auc.values())
            if a.capacity_only:
                np.savez(a.capacity_only, V=V, values=val, auc=np.array(out["rotation_auc"]))
        near = earlier_neighbours(V, 0.91, torch, dev)
        out["check_window"] = {}
        for c in (250, 1000, 4000):             # rows 100,000-109,999: the published runs give the expected ratios
            for name, cls in FAST.items():
                w = [[e for e in x if e >= 100_000] for x in near[100_000:110_000]]
                r = serve_log([[]] * 100_000 + w, keys, G, val, cls(c), c, 100_000, 110_000)
                out["check_window"][f"{name}|C={c}"] = {k: r[k] for k in ("correct_hit_ratio_pct", "false_hit_rate_pct")}
        print("check window", {k: (round(v["correct_hit_ratio_pct"], 2), round(v["false_hit_rate_pct"], 2)) for k, v in out["check_window"].items()}, flush=True)
        save()
        # the log cannot fill a cache larger than its number of misses without eviction
        out["misses_without_eviction"] = round(len(Q) * (1 - sum(serve_log(near, keys, G, val, FAST["LRU"](len(Q)), len(Q))[k] for k in ("correct_hit_ratio_pct", "false_hit_rate_pct")) / 100))
        print("misses without eviction", out["misses_without_eviction"], flush=True)
        out["capacity"] = capacity_sweep(caps, near, keys, G, val.tolist())
        save()
    if a.capacity_only:                         # the same scan as in the reference sweep, to compare this machine with that of the other results
        out["machine_check_scan_cpu_1thread_ms"] = neighbour_scan((50_000,), dim, V, "cpu", torch, 200)
        out["done"] = True
        save()
        print("ALL DONE", flush=True)
        return
    print("reference sweep", flush=True)
    out["scan_cpu_1thread_ms"] = neighbour_scan(sizes, dim, V, "cpu", torch, n_time)
    save()
    if dev == "cuda":
        out["scan_gpu_ms"] = neighbour_scan(sizes, dim, V, dev, torch, n_time)
        save()

    print("training", flush=True)
    t0 = now()
    ref = Reference(Q[:Rn], X_(0, Rn))
    t1 = now()
    F, Y = zip(*(offline_features(Q[s:s + n], X_(s, n), ref, torch, dev) for s, n in T))
    t2 = now()
    clf = lgb.LGBMClassifier(**LGB, n_jobs=os.cpu_count())
    clf.fit(np.concatenate(F), np.concatenate(Y))
    t3 = now()
    booster = clf.booster_
    words_bytes = sum(len(w.encode()) + 4 for w in ref.df)
    out["training"] = {"reference_statistics_s": t1 - t0, "training_features_s": t2 - t1, "fit_s": t3 - t2, "rows": int(sum(map(len, Y))),
                       "model_bytes": len(booster.model_to_string().encode()), "trees": booster.num_trees(), "features": int(F[0].shape[1]),
                       "reference_vectors_bytes": int(ref.X.nbytes), "history_vectors_bytes": HISTORY * dim * 4,
                       "distinct_reference_words": len(ref.df), "word_table_payload_bytes": words_bytes,
                       "projection_bytes": int(ref.pc.nbytes + ref.mu.nbytes)}
    print(out["training"], flush=True)
    save()

    from sklearn.metrics import roc_auc_score
    s, n = E[0]
    Qe, Xe, Ge = Q[s:s + n], X_(s, n), G[s:s + n]
    Fe, ye = offline_features(Qe, Xe, ref, torch, dev)
    val = booster.predict(Fe)
    out["evaluation_auc"] = float(roc_auc_score(ye, val))
    print("components, AUC", out["evaluation_auc"], flush=True)
    out["components_ms"], out["online_vs_offline_features"] = {}, {}
    for d in ["cpu"] + (["cuda"] if dev == "cuda" else []):
        f = OnlineFeatures(ref, dim, d)
        parts = {k: [] for k in ("lexical", "neighbours", "projection", "classifier", "remember")}
        diff_n = diff_v = 0.0
        step = max(1, n // 1000)
        for t in range(n):
            if t % step == 0:
                b = [now()]
                x1 = f.lexical(Qe[t]); b.append(now())
                x2 = f.neighbours(Xe[t]); b.append(now())
                x3 = f.project(Xe[t]).tolist(); b.append(now())
                p = booster.predict(np.array([x1 + x2 + x3]), num_threads=1)[0]; b.append(now())
                f.remember(Qe[t], Xe[t]); b.append(now())
                for k, i in zip(parts, range(5)):
                    parts[k].append(b[i + 1] - b[i])
                diff_n = max(diff_n, float(np.abs(np.array(x1 + x2 + x3) - Fe[t]).max()))
                diff_v = max(diff_v, abs(float(p) - float(val[t])))
            else:
                f.remember(Qe[t], Xe[t])
        out["components_ms"][d] = {k: stats(v[20:]) for k, v in parts.items()}
        out["online_vs_offline_features"][d] = {"max_abs_feature_diff": diff_n, "max_abs_prediction_diff": diff_v}
        print(d, {k: round(v["mean"], 4) for k, v in out["components_ms"][d].items()}, out["online_vs_offline_features"][d], flush=True)
        save()

    print("replay", flush=True)
    out["replay"] = {}
    for cap in rcaps:
        for name in FAST:
            for d in (["cpu", "cuda"] if name == "ReuseGate" and dev == "cuda" else ["cpu"]):
                r, _ = online_replay(Qe, Xe, Ge, cap, 0.91, name, booster, ref, d)
                out["replay"][f"{name}|C={cap}|{d}"] = r
                print(f"    {name:10s} C={cap} {d}: {r['per_request_ms']:.4f} ms/request  correct {r['correct_hit_ratio_pct']:.2f}  false {r['false_hit_rate_pct']:.2f}", flush=True)
                save()
    print("verify", flush=True)
    m = min(n, a.n)
    out["verify"] = verify(Qe[:m], Xe[:m], Ge[:m], val[:m].tolist(), tcaps, 0.91)
    out["done"] = True
    save()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default="data/external/sembenchmark_searchqueries.parquet")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--verify-only", default=None)
    ap.add_argument("--capacity-only", default=None)
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--caps", type=int, nargs="+", default=[250, 1000])
    main(ap.parse_args())
