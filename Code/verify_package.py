"""Verification of the submitted package. Usage: py verify_package.py [folder of a re-run that holds work/]
(1) SHA-256 of every file listed in 07_Data/CHECKSUMS_sha256.csv that is present; (2) SHA-256 of the registered scripts against
prospective_lock.json; (3) the numbered scripts differ from the registered originals only in paths, file names and imports;
(4) the data window ends at the last ERA5 step in code and results; (5) optionally, every number of the result files against a re-run
(recorded computing times are ignored)."""
import csv
import difflib
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "07_Data")
REG = next(p for p in (os.path.join(ROOT, "registered_files"), os.path.join(ROOT, "06_Supplementary", "registered_files")) if os.path.isdir(p))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
bad = []

rows = list(csv.DictReader(open(os.path.join(DATA, "CHECKSUMS_sha256.csv"), encoding="utf-8")))
here = [r for r in rows if os.path.exists(os.path.join(DATA, r["file"]))]
wrong = [r["file"] for r in here if sha(os.path.join(DATA, r["file"])) != r["sha256"]]
bad += wrong
print(f"(1) data and result files: {len(here) - len(wrong)}/{len(here)} match ({len(rows) - len(here)} of the {len(rows)} listed files are not in this copy)")

lock = json.load(open(os.path.join(REG, "prospective_lock.json")))
py = {os.path.basename(k.replace("\\", "/")): v for k, v in lock["frozen_files"].items() if k.endswith(".py")}
wrong = [k for k, v in py.items() if not os.path.exists(os.path.join(REG, k)) or sha(os.path.join(REG, k)) != v]
bad += wrong
print(f"(2) registered scripts: {len(py) - len(wrong)}/{len(py)} match the lock of {lock['registered_utc']}")

order = {r[0]: r[1] for r in list(csv.reader(open(os.path.join(HERE, "RUN_ORDER.csv"), encoding="utf-8-sig")))[1:]}
pairs = [(n, o) for n, o in order.items()] + [(f, f) for f in ("m2lib.py", "closure.py", "forcing.py")]
allowed = re.compile(r"inp\(|M1WORK|NIST|import|Project_math|S\d\d_|\b\d\d[a-z]?_[a-z_0-9]+|common")
n_cmp, odd = 0, []
for new, old in pairs:
    if not os.path.exists(os.path.join(REG, old)):
        continue
    n_cmp += 1
    a = open(os.path.join(REG, old), encoding="utf-8").read().splitlines()
    b = open(os.path.join(HERE, new), encoding="utf-8").read().splitlines()
    for d in difflib.unified_diff(a, b, lineterm="", n=0):
        if d[:1] in "+-" and d[:3] not in ("+++", "---") and not allowed.search(d):
            odd.append((new, d))
bad += [str(x) for x in odd]
print(f"(3) numbered scripts against the registered originals: {n_cmp} compared, {len(odd)} differences other than paths, names and imports")

y2 = re.search(r'^Y2 = \("([^"]+)", "([^"]+)"\)', open(os.path.join(HERE, "common.py"), encoding="utf-8").read(), re.M).groups()
y2r = re.search(r'^Y2 = \("([^"]+)", "([^"]+)"\)', open(os.path.join(REG, "common.py"), encoding="utf-8").read(), re.M).groups()
res = os.path.join(DATA, "D6_results")
per = json.load(open(os.path.join(res, "stats_predictive.json")))["periods"]["Year2"]
days = (int(y2[1][8:10]) - 1) + 30 + 365 + int(y2[1][11:13]) / 24          # 1 Sep 2025 to 9 Oct 2026 16:00
ok4 = y2 == y2r == ("2025-09-01", "2026-10-09 16:00") and abs(per["days"] - days) < 0.01
if not ok4:
    bad.append("data window")
print(f"(4) data window: code {y2[1]}, registered {y2r[1]}, Year 2 in results {per['days']:.3f} d, {'consistent' if ok4 else 'INCONSISTENT'}")


def nums(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from nums(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from nums(v, f"{p}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield p, float(x)


if len(sys.argv) > 1:
    tot = same = 0
    worst = []
    for f in sorted(glob.glob(os.path.join(res, "stats_*.json"))):
        g = os.path.join(sys.argv[1], "work", os.path.basename(f))
        if not os.path.exists(g):
            bad.append("not re-created: " + os.path.basename(f))
            continue
        a, b = (dict(nums(json.load(open(x, encoding="utf-8")))) for x in (f, g))
        a = {k: v for k, v in a.items() if "second" not in k}
        if set(a) - set(b):
            bad.append("missing numbers in " + os.path.basename(f))
        d = [(abs(a[k] - b[k]) / max(abs(a[k]), 1e-12), k) for k in a if k in b and a[k] != b[k] and a[k] == a[k]]
        tot, same = tot + len(a), same + len(a) - len(d)
        if d:
            worst.append((max(d)[0], os.path.basename(f), max(d)[1], len(d)))
    print(f"(5) re-run: {same}/{tot} numbers identical")
    for w in sorted(worst, reverse=True):
        print(f"    {w[1]}: {w[3]} differ, largest relative difference {w[0]:.2e} at {w[2]}")
    if worst and max(worst)[0] > 1e-3:
        bad.append("re-run differs by more than 0.1%")
print("PASS" if not bad else "FAIL: " + "; ".join(bad[:10]))
sys.exit(bool(bad))
