import sys, time, os, json, statistics
sys.path.insert(0, '/tmp/fm')
import numpy as np
from pathlib import Path
import app.data.demo_seed as DS
from app.data.store import Store
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 92
base = DS.PEOPLE
DS.PEOPLE = [(f"nv{i+1:03d}", f"Demo {i+1:03d}", i % 3) + tuple(base[i % len(base)][3:]) for i in range(N)]
db = Path(f'/tmp/scale/fm_{N}x{DAYS}.db')
for p in [db, Path(str(db)+'-wal'), Path(str(db)+'-shm')]:
    if p.exists(): p.unlink()
st = Store(db)
t = time.time(); info = DS.seed(st, days=DAYS); t_seed = time.time() - t
st.close(); st = Store(db)
import sqlite3
c = sqlite3.connect(str(db))
c.execute('pragma wal_checkpoint(TRUNCATE)')
size = os.path.getsize(db)
n = c.execute('select count(*) from minute_stats').fetchone()[0]
t1 = c.execute('select max(ts) from minute_stats').fetchone()[0] + 60
uid = c.execute("select id from users where username='nv001'").fetchone()[0]
def bench(f, n=5):
    f(); ts = []
    for _ in range(n):
        a = time.perf_counter(); f(); ts.append((time.perf_counter() - a) * 1e3)
    return round(statistics.median(ts), 1)
res = {"employees": N, "calendar_days": DAYS, "minute_records": n, "events": info["events"],
       "db_bytes": size, "bytes_per_record": size / n, "seed_seconds": round(t_seed, 1)}
for label, span in (("1d", 86400), ("14d", 14 * 86400), ("90d", 90 * 86400)):
    t0 = t1 - span
    res[f"q_{label}"] = {
        "overview_by_user": bench(lambda: st.summary_by_user(t0, t1)),
        "by_department": bench(lambda: st.summary_by_department(t0, t1)),
        "daily_company": bench(lambda: st.daily(t0, t1)),
        "hourly_one_employee": bench(lambda: st.hourly(t0, t1, user_id=uid)),
        "heatmap_one_employee": bench(lambda: st.heatmap(t0, t1, user_id=uid)),
        "export_all_rows": bench(lambda: st.export_rows(t0, t1), n=3),
    }
res["minutes_one_employee_1d"] = bench(lambda: st.minutes(uid, t1 - 86400, t1))
res["live_status"] = bench(lambda: st.live_status())
import platform
res["cpu"] = [l for l in open('/proc/cpuinfo') if 'model name' in l][0].split(':')[1].strip(); res["ncpu"] = os.cpu_count()
res["sqlite"] = sqlite3.sqlite_version
print(json.dumps(res, indent=1))
json.dump(res, open(f'/tmp/scale/bench_store_{N}x{DAYS}.json', 'w'), indent=1)
