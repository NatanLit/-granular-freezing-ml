"""Build the portable offline demo package (demo_portable/).

  python poster/src/build_portable.py            # trace + copy app files (fast, re-runnable)
  python poster/src/build_portable.py --runtime  # also download embeddable Python + pip install

Run with the project's .venv Python. App files are found by tracing: the workload is
executed in a subprocess with sys.addaudithook recording every file opened under the
project root (also inside a spawned DSMC worker process).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'demo_portable'
APP = OUT / 'app'
PYV = '3.12.10'
EXCLUDE_TOP = {'data', 'logs', '.git', '.venv', 'demo_portable', 'poster', 'report', 'docs', 'figs', '__pycache__'}
EXCLUDE_NAMES = {'TASK.txt'}
ALWAYS = ['v4/src/demo_web.py', 'v4/src/demo_gui.py']

TRACE_HELPER = r'''
import os, sys, atexit
ROOT = os.path.normcase(os.path.abspath(os.environ['PB_ROOT']))
OUTF = os.environ['PB_OUT']
seen = set()
def hook(ev, args):
    if ev == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try: seen.add(os.path.abspath(os.fsdecode(args[0])))
        except Exception: pass
def dump():
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if f: seen.add(os.path.abspath(f))
    with open(OUTF, 'a', encoding='utf-8') as fh:
        for p in seen:
            if os.path.normcase(p).startswith(ROOT) and os.path.isfile(p):
                fh.write(p + '\n')
def install():
    sys.addaudithook(hook); atexit.register(dump)
def traced_worker(args):
    install()
    sys.path.insert(0, os.path.join(os.environ['PB_ROOT'], 'v4', 'src'))
    import demo_gui as G
    r = G.dsmc_worker(args)
    dump()
    return 1
'''

TRACE_MAIN = r'''
import sys, os, time
def main():
    sys.path.insert(0, os.environ['PB_HELPER'])
    import pb_trace; pb_trace.install()
    root = os.environ['PB_ROOT']
    sys.path.insert(0, os.path.join(root, 'v4', 'src'))
    import demo_gui as G
    eng = G.Engine(want_curves=True)
    while eng.curves_state == 'loading': time.sleep(0.2)
    for p in G.PRESETS: eng.predict(*p[1:4])
    web = os.path.join(root, 'v4', 'src', 'demo_web.py')
    if os.path.exists(web):
        try:
            from streamlit.testing.v1 import AppTest
            AppTest.from_file(web, default_timeout=180).run()
        except Exception as e:
            print('AppTest skipped:', repr(e)[:200])
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1) as ex:
        ex.submit(pb_trace.traced_worker, (300, 0.2, 0.012, 20000000)).result()
if __name__ == '__main__':
    main()
'''


def asset_files():
    """Paths listed in module-level ASSET_FILES of demo_web.py (parsed with ast, not executed)."""
    import ast
    web = ROOT / 'v4' / 'src' / 'demo_web.py'
    out = set()
    if not web.exists(): return out
    for node in ast.parse(web.read_text(encoding='utf-8')).body:
        tg = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == 'ASSET_FILES' for t in tg):
            try: vals = ast.literal_eval(node.value)
            except Exception: sys.exit('ASSET_FILES must be a literal list of strings')
            for v in vals:
                if (ROOT / v).is_file(): out.add(Path(v))
                else: print('WARNING: asset missing:', v)
    return out


def trace():
    tmp = Path(tempfile.mkdtemp(prefix='pbtrace_'))
    (tmp / 'pb_trace.py').write_text(TRACE_HELPER, encoding='utf-8')
    (tmp / 'pb_main.py').write_text(TRACE_MAIN, encoding='utf-8')
    outf = tmp / 'files.txt'
    env = dict(os.environ, PB_ROOT=str(ROOT), PB_OUT=str(outf), PB_HELPER=str(tmp), PYTHONPATH=str(tmp))
    py = ROOT / '.venv' / 'Scripts' / 'python.exe'
    r = subprocess.run([str(py), str(tmp / 'pb_main.py')], env=env, cwd=str(tmp), capture_output=True, text=True)
    if r.returncode != 0 or not outf.exists():
        sys.exit('trace failed:\n' + r.stderr[-1500:])
    files = set()
    for line in outf.read_text(encoding='utf-8').splitlines():
        p = Path(line)
        try: rel = p.relative_to(ROOT)
        except ValueError: continue
        if rel.parts[0] in EXCLUDE_TOP or rel.name in EXCLUDE_NAMES or p.suffix == '.pyc':
            continue
        files.add(rel)
    for a in ALWAYS:
        if (ROOT / a).exists(): files.add(Path(a))
    files.update(asset_files())
    shutil.rmtree(tmp, ignore_errors=True)
    return sorted(files)


def copy_app(files):
    n = size = 0
    for rel in files:
        dst = APP / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
        n += 1; size += dst.stat().st_size
    print(f'app: {n} files, {size / 1e6:.1f} MB -> {APP}')


def runtime():
    py = OUT / 'python'
    dl = OUT.parent / 'logs'
    if not (py / 'python.exe').exists():
        z = Path(tempfile.gettempdir()) / f'python-{PYV}-embed-amd64.zip'
        urllib.request.urlretrieve(f'https://www.python.org/ftp/python/{PYV}/python-{PYV}-embed-amd64.zip', z)
        zipfile.ZipFile(z).extractall(py)
    (py / 'python312._pth').write_text('python312.zip\n.\nLib\\site-packages\nimport site\n')
    (py / 'Lib' / 'site-packages').mkdir(parents=True, exist_ok=True)
    gp = Path(tempfile.gettempdir()) / 'get-pip.py'
    urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', gp)
    subprocess.check_call([str(py / 'python.exe'), str(gp), '--no-warn-script-location'])
    freeze = subprocess.check_output([str(ROOT / '.venv/Scripts/python.exe'), '-m', 'pip', 'freeze'], text=True)
    req = Path(tempfile.gettempdir()) / 'portable_req.txt'
    req.write_text(''.join(l + '\n' for l in freeze.splitlines() if not l.lower().startswith('pypdf')))
    subprocess.check_call([str(py / 'python.exe'), '-m', 'pip', 'install', '--no-warn-script-location', '--no-cache-dir',
                           '--extra-index-url', 'https://download.pytorch.org/whl/cpu', '-r', str(req)])
    for d in py.rglob('__pycache__'): shutil.rmtree(d, ignore_errors=True)
    print('runtime ready')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runtime', action='store_true', help='also (re)build embedded Python + packages')
    a = ap.parse_args()
    if a.runtime: runtime()
    copy_app(trace())
