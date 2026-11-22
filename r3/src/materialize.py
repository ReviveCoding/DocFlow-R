import gzip, json
from data import AD, REG, IN, STORE, RES, read, write, sha_file, digest, write_representation


def main():
    import os, time

    STORE.mkdir(exist_ok=True, parents=True)
    lock = (STORE / "materialize.lock").open("a+b")
    if not lock.tell():
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    if os.name == "nt":
        import msvcrt

        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(2)
    else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX)
    if (STORE / "source_ready.json").exists():
        return
    ctl = read(RES / "preoutcome_controls.json")
    assert ctl["registry_sha256"] == sha_file(STORE / "registry.json")
    reg = read(STORE / "registry.json")
    for c in (AD, REG):
        with gzip.open(IN / c / "dataset.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                i = digest(c + "\0" + row["filename"])[:24]
                if i in reg and reg[i]["role"] != "excluded":
                    write_representation(row, reg[i])
    write(STORE / "source_ready.json", {"registry_sha256": ctl["registry_sha256"]})


if __name__ == "__main__":
    main()
