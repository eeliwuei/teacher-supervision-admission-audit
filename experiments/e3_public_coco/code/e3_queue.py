#!/usr/bin/env python3
"""E3 queue runner: N lanes on physical GPU 2, each job = train one arm/seed then run the unified evaluator.

Usage: CUDA_VISIBLE_DEVICES=2 python e3_queue.py --jobs jobs.txt --lanes N --epochs E [--batch 32] --tag main
jobs.txt: one "ARM SEED" per line, executed in file order (a lane takes the next unstarted job).
Chain log lines: START <name> / DONE <name> train_rc=<rc> eval_rc=<rc>. A job whose run directory already exists is
skipped (never overwritten) unless only its evaluation is missing.
"""
import argparse, os, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_common as K

if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
    sys.exit("REFUSED: CUDA_VISIBLE_DEVICES must be exactly '2'")
PY = sys.executable
LOCK = threading.Lock()
PROCS = set()
MIN_START_GB = 45.0   # do not start a job unless this much host RAM is available
PANIC_GB = 20.0       # if available host RAM falls below this, kill every E3 child and stop the queue
MAX_LANES = 2         # GPU 2 time-slices between processes (lanes add no throughput) and each job holds ~20 GB of host RAM


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def run_child(cmd, logfile, env):
    """Run a child in its own process group so the RAM watchdog can kill it together with its loader workers."""
    import signal
    with open(logfile, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd="/deepet/police_ai_video", start_new_session=True)
        with LOCK:
            PROCS.add(p)
        try:
            return p.wait()
        finally:
            with LOCK:
                PROCS.discard(p)
            try:
                os.killpg(p.pid, signal.SIGKILL)  # reap any orphaned loader workers
            except ProcessLookupError:
                pass


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--lanes", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra", default="", help="extra arguments passed to e3_train.py (the frozen recipe)")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
    chain = os.path.join(K.E3, "logs", f"chain_{a.tag}.log")
    it = iter(jobs)

    def log(msg):
        with LOCK:
            with open(chain, "a") as f:
                f.write(f"{stamp()} {msg}\n")

    def lane(i):
        while True:
            with LOCK:
                job = next(it, None)
            if job is None:
                return
            if os.path.exists(os.path.join(K.E3, "STOP")):
                log(f"lane{i} STOP file present; not starting {job}")
                return
            arm, seed = job
            name = f"{arm}_seed{seed}_e3"
            run = os.path.join(K.E3, "runs", name)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="2", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
            trc = "skip"
            if not os.path.exists(run):
                while mem_available_gb() < MIN_START_GB and not os.path.exists(os.path.join(K.E3, "STOP")):
                    log(f"lane{i} waiting: MemAvailable {mem_available_gb():.1f} GB < {MIN_START_GB} GB")
                    time.sleep(60)
                if os.path.exists(os.path.join(K.E3, "STOP")):
                    return
                log(f"START {name} lane={i} mem_avail_gb={mem_available_gb():.1f}")
                trc = run_child([PY, os.path.join(K.CODE, "e3_train.py"), "--arm", arm, "--seed", seed, "--epochs", str(a.epochs),
                                 "--batch", str(a.batch), "--workers", str(a.workers)] + a.extra.split(),
                                os.path.join(K.E3, "logs", f"{name}.train.log"), env)
            erc = "skip"
            if os.path.exists(os.path.join(run, "E3_TRAIN_DONE")) and not os.path.exists(os.path.join(K.E3, "eval", name, "metrics_e3.json")):
                erc = run_child([PY, os.path.join(K.CODE, "e3_eval.py"), "--name", name, "--ckpt", os.path.join(run, "weights/last.pt")],
                                os.path.join(K.E3, "logs", f"{name}.eval.log"), env)
            log(f"DONE {name} train_rc={trc} eval_rc={erc}")

    if a.lanes > MAX_LANES or a.batch > 32 or a.workers > 4:
        sys.exit(f"REFUSED: lanes<={MAX_LANES}, batch<=32, workers<=4 (host RAM safety; see E3_BENCHMARK_AND_PLAN.md)")
    log(f"QUEUE {a.tag} start jobs={len(jobs)} lanes={a.lanes} epochs={a.epochs} batch={a.batch} extra={a.extra!r}")

    def watchdog():
        import signal
        while True:
            time.sleep(5)
            if mem_available_gb() < PANIC_GB:
                open(os.path.join(K.E3, "STOP"), "w").write("RAM watchdog\n")
                log(f"RAM WATCHDOG: MemAvailable {mem_available_gb():.1f} GB < {PANIC_GB} GB; killing all E3 children and stopping")
                with LOCK:
                    ps = list(PROCS)
                for p in ps:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                return

    threading.Thread(target=watchdog, daemon=True).start()
    ts = [threading.Thread(target=lane, args=(i,)) for i in range(a.lanes)]
    for t in ts:
        t.start()
        time.sleep(20)  # stagger start-up (dataset cache scan, AMP check)
    for t in ts:
        t.join()
    log(f"QUEUE {a.tag} ALL DONE")


if __name__ == "__main__":
    main()
