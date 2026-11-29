import sys, time, json, shutil, os, platform, sqlite3
sys.path.insert(0, '/tmp/fm')
import numpy as np
from pathlib import Path
from app.core.model_zoo import load_app_models, temporal_stats
am = load_app_models(Path('/tmp/fm/models'))
print('errors', am.errors)
rng = np.random.default_rng(0)
def bench(f, n=2000, warm=50):
    for _ in range(warm): f()
    ts=[]
    for _ in range(n):
        t=time.perf_counter(); f(); ts.append((time.perf_counter()-t)*1e3)
    ts=np.array(ts); return dict(p50=float(np.median(ts)), p95=float(np.percentile(ts,95)), mean=float(ts.mean()))
seq60 = rng.normal(size=(60,8)).astype(np.float32)
x80 = temporal_stats(seq60)[None]
res = {}
res['stats80'] = bench(lambda: temporal_stats(seq60))
res['hgb'] = bench(lambda: am.drowsy_hgb.predict_proba(x80))
res['yawn_lstm'] = bench(lambda: am.yawn.predict_proba([seq60[None], x80]), n=1000)
res['drowsy_lstm'] = bench(lambda: am.drowsy_lstm.predict_proba([seq60[None], x80]), n=1000)
z=np.load('/tmp/fm/models/drowsy_hgb.npz'); print({k:z[k].shape for k in z.files})
res['hgb_trees'] = int(len(z['tree_class']))
for k in ['yawn','drowsy_lstm']:
    W=np.load(f'/tmp/fm/models/{"yawn_lstm" if k=="yawn" else "drowsy_lstm"}.npz')
    res[k+'_params']=int(sum(W[f].size for f in W.files))
# dashboard queries
shutil.copy('/tmp/fm/data/fatigue_monitor.db','/tmp/fmdb.db')
from app.data.store import Store
st = Store(Path('/tmp/fmdb.db'))
c = sqlite3.connect('/tmp/fmdb.db')
t1 = c.execute('select max(ts) from minute_stats').fetchone()[0]+60; t0=t1-14*86400
uid = c.execute("select id from users where username='nv01'").fetchone()[0]
q = {
 'summary_by_user_14d': lambda: st.summary_by_user(t0,t1),
 'summary_by_department_14d': lambda: st.summary_by_department(t0,t1),
 'daily_14d': lambda: st.daily(t0,t1),
 'hourly_user_14d': lambda: st.hourly(t0,t1,user_id=uid),
 'heatmap_user_14d': lambda: st.heatmap(t0,t1,user_id=uid),
 'minutes_user_1d': lambda: st.minutes(uid,t1-86400,t1),
 'export_rows_all_14d': lambda: st.export_rows(t0,t1),
 'live_status': lambda: st.live_status(),
}
res['queries']={k:bench(f,n=30,warm=3) for k,f in q.items()}
n=c.execute('select count(*) from minute_stats').fetchone()[0]
res['db_bytes']=os.path.getsize('/tmp/fm/data/fatigue_monitor.db'); res['n_minutes']=n
try:
    rows=c.execute("select name, sum(pgsize) from dbstat group by name").fetchall(); res['dbstat']=dict(rows)
except Exception as e: res['dbstat']=str(e)
res['cpu']=platform.processor() or platform.machine(); res['python']=platform.python_version(); res['numpy']=np.__version__
try: res['cpuinfo']=[l for l in open('/proc/cpuinfo') if 'model name' in l][0].strip()
except: pass
res['ncpu']=os.cpu_count()
print(json.dumps(res,indent=1))
json.dump(res,open('/tmp/bench_container.json','w'),indent=1)
