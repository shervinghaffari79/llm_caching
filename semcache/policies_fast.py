"""
Constant- or logarithmic-time versions of the replacement and admission policies, for the overhead measurements of
experiment 57.

The policies in `cache.py` and `exp35` choose a victim by scanning every entry, which is simple and correct but hides
the cost that a policy has in a deployment. The versions here take the same decisions with standard data structures:

  FastLRU        linked hash map, O(1)
  FastLFU        frequency heap with lazy deletion, O(log C); ties go to the oldest entry
  FastWTinyLFU   LRU window + main segment ordered by an aged frequency, exact counts in a hash table of the last
                 `history` requests, O(log C)
  FastReuseGate  heap over the predicted value with exponential ageing, O(log C)

Exponential ageing does not change the order of two entries, so a heap key is time-invariant:
v * 0.5 ** ((now - last) / h) is ordered like log2(v) + last / h.

`exp57_policy_overhead.py --verify` replays the same requests through both versions and compares every victim.
"""
from __future__ import annotations

import heapq
import math
from collections import OrderedDict, deque


class FastLRU:
    name = "LRU"

    def __init__(self, capacity: int):
        self.order: OrderedDict = OrderedDict()

    def on_query(self, key):
        pass

    def on_hit(self, e):
        self.order.move_to_end(e)

    def on_insert(self, e, key, value=None):
        self.order[e] = None

    def victim(self):
        return self.order.popitem(last=False)[0]


class _LazyHeap:
    """Min-heap of (key, tie, id) in which an update pushes a new record and stale records are skipped."""

    def __init__(self):
        self.h: list = []
        self.cur: dict = {}

    def set(self, e, key, tie):
        rec = (key, tie, e)
        self.cur[e] = rec
        heapq.heappush(self.h, rec)
        if len(self.h) > 2 * len(self.cur) + 64:
            self.h = list(self.cur.values())
            heapq.heapify(self.h)

    def peek(self):
        h, cur = self.h, self.cur
        while cur.get(h[0][2]) is not h[0]:
            heapq.heappop(h)
        return h[0]

    def discard(self, e):
        self.cur.pop(e, None)

    def pop(self):
        rec = self.peek()
        heapq.heappop(self.h)
        del self.cur[rec[2]]
        return rec[2]

    def __len__(self):
        return len(self.cur)


class FastLFU:
    name = "LFU"

    def __init__(self, capacity: int):
        self.q, self.t = _LazyHeap(), 0

    def on_query(self, key):
        pass

    def on_hit(self, e):
        f, s, _ = self.q.cur[e]
        self.q.set(e, f + 1, s)

    def on_insert(self, e, key, value=None):
        self.t += 1
        self.q.set(e, 1, self.t)

    def victim(self):
        return self.q.pop()


class FastWTinyLFU:
    """Settings of the paper: window 0.3 C, half-life 2 C, exact counts over the last 8 C requests."""
    name = "W-TinyLFU"

    def __init__(self, capacity: int, window: float = 0.3, mult: float = 2):
        self.C, self.wcap = capacity, max(1, int(round(window * capacity)))
        self.h = mult * capacity
        self.H = int(min(4 * self.h, 16 * capacity))
        self.t = 0
        self.hist: deque = deque()              # (step, key) of the remembered requests
        self.count: dict = {}                   # key -> aged count, scaled by 2 ** (t / h)
        self.win: OrderedDict = OrderedDict()   # entries of the window, least recent first
        self.main = _LazyHeap()
        self.key: dict = {}
        self.ev: dict = {}                      # entry -> scaled evidence, its inserting request excluded
        self.seq: dict = {}
        self.of: dict = {}                      # key -> cached entry

    def _w(self, t):
        return 2.0 ** (t / self.h)

    def on_query(self, key):
        self.t += 1
        w = self._w(self.t)
        self.hist.append((self.t, key))
        self.count[key] = self.count.get(key, 0.0) + w
        if len(self.hist) > self.H:
            t0, k0 = self.hist.popleft()
            c = self.count[k0] - self._w(t0)
            if c > 1e-9 * w:
                self.count[k0] = c
            else:
                del self.count[k0]
        self.credited = self.of.get(key)
        if self.credited is not None:
            self._credit(self.credited, w)

    def _credit(self, e, w):
        self.ev[e] += w
        if e not in self.win:
            self.main.set(e, self.ev[e], self.seq[e])

    def on_hit(self, e):
        if e != self.credited:
            self._credit(e, self._w(self.t))
        if e in self.win:
            self.win.move_to_end(e)

    def on_insert(self, e, key, value=None):
        w = self._w(self.t)
        c = self.count[key] - w
        self.ev[e] = c if c > 1e-9 * w else 0.0
        self.key[e], self.seq[e], self.of[key] = key, self.t, e
        self.win[e] = None
        while len(self.win) > self.wcap and len(self.ev) <= self.C:
            m = self.win.popitem(last=False)[0]
            self.main.set(m, self.ev[m], self.seq[m])

    def victim(self):
        if len(self.win) > self.wcap:
            cand = next(iter(self.win))
            if len(self.main) and self.ev[cand] > self.main.peek()[0]:
                del self.win[cand]
                v = self.main.pop()
                self.main.set(cand, self.ev[cand], self.seq[cand])
            else:
                del self.win[cand]
                v = cand
        elif len(self.main):
            v = self.main.pop()
        else:
            v = self.win.popitem(last=False)[0]
        k = self.key.pop(v)
        if self.of.get(k) == v:
            del self.of[k]
        del self.ev[v], self.seq[v]
        return v


class FastReuseGate:
    """Value order of ReuseGate for a value that was predicted at arrival; half-life 4 C."""
    name = "ReuseGate"

    def __init__(self, capacity: int, mult: float = 4):
        self.h, self.t = mult * capacity, -1
        self.q, self.lv = _LazyHeap(), {}

    def on_query(self, key):
        self.t += 1

    def on_hit(self, e):
        self.q.set(e, self.lv[e] + self.t / self.h, self.t)

    def on_insert(self, e, key, value=None):
        self.lv[e] = math.log2(value) if value > 0 else -math.inf
        self.q.set(e, self.lv[e] + self.t / self.h, self.t)

    def victim(self):
        v = self.q.pop()
        del self.lv[v]
        return v


FAST = {p.name: p for p in (FastLRU, FastLFU, FastWTinyLFU, FastReuseGate)}
