"""Build loss masks from only the labels bought for an acquisition document."""

from collections import defaultdict
import numpy as np
from fields import label_for, row_mapping


def make_frame(doc, ss, full, acquired, idx, g=None):
    tags = {}
    presence = defaultdict(list)
    row_ids = {}
    slot_by = {s["sid"]: s for s in ss}
    span_ids = defaultdict(set)

    def span(k, v, sid=None):
        for pos, w in enumerate(v["words"]):
            point = (v["page"], w)
            tags[point] = 1 + 2 * idx[k] + (pos > 0)
            if sid is not None:
                span_ids[point].add(sid)

    def supervised(s, label):
        if label is None or s["anchor"] < 0:
            return
        point = (s["page"], s["anchor"])
        presence[point].append((idx[s["key"]], int(label["status"] == "present"), s["sid"]))

    if full:
        if g is None:
            raise ValueError("full supervision requires original training annotations")
        map_ = row_mapping(doc, ss, g)
        for k, vs in g["single"].items():
            if k in idx:
                for v in vs:
                    span(k, v)
        for j, row in enumerate(g["rows"]):
            for k, v in row.items():
                if k not in idx:
                    continue
                span(k, v)
                for w in v["words"]:
                    row_ids[(v["page"], w)] = j
        for s in ss:
            supervised(s, label_for(s, g, map_))
    else:
        for sid, answer in acquired.items():
            s = slot_by[sid]
            supervised(s, answer)
            for v in answer["values"]:
                span(s["key"], v, sid)
    return tags, presence, row_ids, span_ids


def arrays(own, pg, full, frame):
    tags, pres, rowids, spanids = frame
    yy = np.full(len(own), -100, dtype=np.int64)
    pr = []
    rr = defaultdict(list)
    active = set()
    for t in np.flatnonzero(own >= 0):
        key = pg, int(own[t])
        yy[t] = tags.get(key, 0 if full else -100)
        if not full:
            active.update(spanids.get(key, ()))
        for k, y, sid in pres.get(key, ()):
            pr.append((int(t), k, y))
            if not full:
                active.add(sid)
        if key in rowids:
            rr[rowids[key]].append(int(t))
    positives = []
    negatives = []
    groups = list(rr.values())
    for j, tt in enumerate(groups):
        if len(tt) > 1:
            positives.extend((tt[z], tt[(z + 1) % len(tt)], 1) for z in range(min(4, len(tt))))
        if len(groups) > 1:
            other = groups[(j + 1) % len(groups)]
            negatives.extend((t, other[z % len(other)], 0) for z, t in enumerate(tt[:4]))
    return yy, pr, positives + negatives, active
