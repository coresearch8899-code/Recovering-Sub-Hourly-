"""Run the whole pipeline in order: py run_all.py [first step] [last step]   e.g. py run_all.py S01 S06
Outputs go to work/ and figures/ (or to the folder named by M2_OUT). S15 (download) is skipped; the data are included in 07_Data."""
import glob, os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__))
steps = sorted(os.path.basename(f) for f in glob.glob(os.path.join(here, "S[0-9][0-9]_*.py")))
lo, hi = (sys.argv[1] if len(sys.argv) > 1 else "S01"), (sys.argv[2] if len(sys.argv) > 2 else "S99")
for s in steps:
    if not lo <= s[:3] <= hi or s.startswith("S15"):
        continue
    for env in ([{"SPLIT": "fwd"}, {"SPLIT": "rev"}] if s.startswith("S05") else [{}]):
        t = time.time()
        r = subprocess.run([sys.executable, "-W", "ignore", s], cwd=here, env={**os.environ, "PYTHONIOENCODING": "utf-8", **env},
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        print(f"{s} {env or ''} exit {r.returncode}  {time.time() - t:.0f} s", flush=True)
        if r.returncode:
            print(r.stderr[-2500:])
            sys.exit(1)
