# -*- coding: utf-8 -*-
"""Write / verify results/SHA256SUMS.txt (SHA-256 of every file in results/).

    python -X utf8 tools/sha256sums.py write
    python -X utf8 tools/sha256sums.py verify

verify prints OK / FAIL / MISSING for each listed file and UNLISTED for files
in results/ that are not in the list; exit status 1 if anything is not OK.
"""
import hashlib, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
LIST = os.path.join(RES, "SHA256SUMS.txt")
IGNORE = {"SHA256SUMS.txt", "desktop.ini", "Thumbs.db", ".DS_Store"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def present():
    return sorted(n for n in os.listdir(RES)
                  if os.path.isfile(os.path.join(RES, n)) and n not in IGNORE)


def write():
    names = present()
    with open(LIST, "w", encoding="utf-8", newline="\n") as f:
        for n in names:
            f.write("%s  results/%s\n" % (sha256(os.path.join(RES, n)), n))
    print("wrote %s (%d files)" % (LIST, len(names)))


def verify():
    listed, bad = set(), 0
    with open(LIST, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            h, p = line.split(None, 1)
            p = p.strip()
            name = p.split("/", 1)[-1]
            listed.add(name)
            path = os.path.join(RES, name)
            if not os.path.exists(path):
                st = "MISSING"
            elif sha256(path) == h:
                st = "OK"
            else:
                st = "FAIL"
            bad += st != "OK"
            print("%-8s %s" % (st, p))
    for n in present():
        if n not in listed:
            print("%-8s results/%s" % ("UNLISTED", n))
            bad += 1
    print("all OK" if not bad else "%d problem(s)" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("write", "verify"):
        sys.exit("usage: sha256sums.py write|verify")
    {"write": write, "verify": verify}[sys.argv[1]]()