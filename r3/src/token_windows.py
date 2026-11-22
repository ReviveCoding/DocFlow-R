import numpy as np


def windows(tok, words):
    texts = [w[0] for w in words]
    boxes = [w[1] for w in words]
    if not texts:
        texts = [" "]
        boxes = [[0, 0, 0, 0]]
    enc = tok(
        texts,
        boxes=boxes,
        truncation=True,
        max_length=512,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )
    wins = []
    best = {}
    for j, seq in enumerate(enc["input_ids"]):
        ids = enc.word_ids(j)
        owner = np.full(len(seq), -1, dtype=np.int32)
        for a, w in enumerate(ids):
            if (
                w is None
                or not words
                or (a and ids[a - 1] == w)
                or enc["offset_mapping"][j][a][0] != 0
            ):
                continue
            distance = min(a, len(seq) - 1 - a)
            if w not in best or distance > best[w][0]:
                best[w] = (distance, j, a)
        wins.append(
            dict(
                input_ids=np.asarray(seq, dtype=np.int32),
                bbox=np.asarray(enc["bbox"][j], dtype=np.int16),
                owner=owner,
            )
        )
    for w, (_, j, a) in best.items():
        wins[j]["owner"][a] = w
    return wins
