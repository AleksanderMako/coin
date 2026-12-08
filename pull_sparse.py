"""Pull sparse-delta Phase 1 results from the pods in pods-sparse.json into runs/sparse/<pod>/; with --delete, delete a
pod once its launcher log says 'all done' and every tag of its job list has a JSON locally, and log it.
Usage: python pull_sparse.py [--delete]"""
import datetime, json, os, re, subprocess, sys
REG = os.path.expanduser("~/Desktop/master-thesis-topic/pods-sparse.json")
STATUS = os.path.expanduser("~/Desktop/master-thesis-topic/status-2026-11-30-sparse-delta.md")
os.chdir(os.path.expanduser("~/Desktop/fu-ml/coin"))
reg = json.load(open(REG))
now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M")
for p in reg["pods"]:
    if p["status"] != "running":
        continue
    cmd = p["ssh"].replace("~", os.path.expanduser("~")).split() + ["-n", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15"]
    dest = f"runs/sparse/{p['name']}"; os.makedirs(dest, exist_ok=True)
    tar = subprocess.run(cmd + ["cd /workspace/coin && tar cz runs/sparse logs 2>/dev/null"], capture_output=True)
    if tar.returncode == 0 and tar.stdout:
        subprocess.run(["tar", "xz", "-C", dest], input=tar.stdout, capture_output=True)
    joblist = re.match(r"(\S+)", p["jobs"][0]).group(1)
    tags = re.findall(r"--tag\s+(\S+)", open(joblist).read())
    have = [t for t in tags if os.path.exists(f"{dest}/runs/sparse/{t}.json")]
    log = os.path.join(dest, p["launcher_log"].replace("/workspace/coin/", ""))
    last = open(log).read().strip().splitlines()[-1] if os.path.exists(log) and open(log).read().strip() else ""
    failed = open(log).read().count("FAILED") if os.path.exists(log) else 0
    print(f"{now} {p['name']}: {len(have)}/{len(tags)} json, {failed} failed, last: {last}", flush=True)
    if "--delete" in sys.argv and last.startswith("all done") and len(have) == len(tags):
        r = subprocess.run(["runpodctl", "pod", "delete", p["pod_id"]], capture_output=True, text=True)
        print(r.stdout.strip()[:200], r.stderr.strip()[:200], flush=True)
        left = subprocess.run(["runpodctl", "pod", "list"], capture_output=True, text=True).stdout
        if p["pod_id"] not in left:
            bal = json.loads(subprocess.run(["runpodctl", "user"], capture_output=True, text=True).stdout)["clientBalance"]
            p["status"], p["deleted_utc"] = "finished, results pulled, deleted", datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="minutes")
            with open(STATUS, "a") as f:
                f.write(f"- {now} UTC: {p['name']} ({p['pod_id']}) finished {len(have)}/{len(tags)} jobs, {failed} FAILED, pulled, "
                        f"deleted; confirmed absent from `runpodctl pod list`. Balance {bal:.2f}.\n")
json.dump(reg, open(REG, "w"), indent=1)
if all(p["status"] != "running" for p in reg["pods"]):
    reg["status"] = "all finished and deleted"; json.dump(reg, open(REG, "w"), indent=1)
    print("ALL DELETED", flush=True)
