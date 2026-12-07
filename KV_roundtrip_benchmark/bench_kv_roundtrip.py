#!/usr/bin/env python3
"""llama.cpp b12939 NVMe slot round-trip benchmark; Linux, standard library only."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
ALL_SIZES = [8192, 32768, 65536]
SERVER_CTX = 262144
NVME_MOUNT = Path('/mnt/pm981')
CACHE_ROOT = NVME_MOUNT / 'KV_save_benchmark'
MIN_CACHE_FREE = 3 * 1024**3


def verify_storage():
    # Fail closed: never write the cache to the root filesystem if NVMe is absent.
    if not os.path.ismount(NVME_MOUNT):
        raise RuntimeError(f'NVMe is not mounted: {NVME_MOUNT}')
    source = subprocess.check_output(['findmnt','-n','-o','SOURCE','--mountpoint',str(NVME_MOUNT)], text=True).strip()
    if source != '/dev/nvme0n1p1':
        raise RuntimeError(f'Unexpected device for {NVME_MOUNT}: {source}; expected /dev/nvme0n1p1')
    if CACHE_ROOT.is_symlink():
        raise RuntimeError(f'Cache root must not be a symbolic link: {CACHE_ROOT}')
    try:
        CACHE_ROOT.mkdir(exist_ok=True)
    except PermissionError as e:
        raise RuntimeError(f'No write permission for {CACHE_ROOT}; see README.txt') from e
    if CACHE_ROOT.stat().st_dev != NVME_MOUNT.stat().st_dev:
        raise RuntimeError(f'Cache root is not on the NVMe filesystem: {CACHE_ROOT}')
    if not os.access(CACHE_ROOT, os.W_OK | os.X_OK):
        raise RuntimeError(f'No write permission for {CACHE_ROOT}; see README.txt')
    if shutil.disk_usage(CACHE_ROOT).free < MIN_CACHE_FREE:
        raise RuntimeError(f'Need at least 3 GiB free on {CACHE_ROOT}')
    if shutil.disk_usage(ROOT).free < 256 * 1024**2:
        raise RuntimeError(f'Need at least 256 MiB free for reports on {ROOT}')
    return source
SAVE_REPEATS = 3
GPU_IDS = '0,1,2,3,4,5'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def api(base, route, data=None, timeout=3600):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(base + route, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            result = json.load(f)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'{route}: HTTP {e.code}: {e.read(4096).decode(errors="replace")}') from e
    if isinstance(result, dict) and 'error' in result:
        raise RuntimeError(f'{route}: {result["error"]}')
    return result


def meminfo():
    d = {}
    with open('/proc/meminfo') as f:
        for line in f:
            key, val = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree', 'Dirty', 'Writeback'):
                d[key] = int(val.split()[0]) / 1024
    return {'ram_used_mib': d['MemTotal'] - d['MemAvailable'],
            'ram_available_mib': d['MemAvailable'],
            'swap_used_mib': d['SwapTotal'] - d['SwapFree'],
            'dirty_mib': d['Dirty'], 'writeback_mib': d['Writeback']}


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


class Monitor:
    def __init__(self, path, ids, period):
        self.path, self.ids, self.period = path, ids.split(','), period
        self.errors = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        with self.path.open('w', buffering=1) as f:
            while not self.stop_event.is_set():
                t0 = time.monotonic()
                gpus = {}
                error = None
                try:
                    r = subprocess.run(['nvidia-smi', '-i', ','.join(self.ids),
                        '--query-gpu=index,uuid,pci.bus_id,power.draw,utilization.gpu,memory.used',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
                    for row in csv.reader(r.stdout.splitlines(), skipinitialspace=True):
                        i, uid, bus, power, util, mem = [x.strip() for x in row]
                        gpus[i] = {'uuid': uid, 'pci_bus_id': bus, 'power_w': num(power),
                                   'util_pct': num(util), 'vram_mib': num(mem)}
                except Exception as e:
                    error = str(e)
                    if error not in self.errors:
                        self.errors.append(error)
                t1 = time.monotonic()
                s = {'utc': utc(), 't': (t0+t1)/2, 'query_s': t1-t0,
                     'gpus': gpus, 'error': error, **meminfo()}
                f.write(json.dumps(s)+'\n')
                self.stop_event.wait(max(0, self.period - (time.monotonic()-t0)))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join()


def sync_file(path):
    with path.open('r+b') as f:
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cold_file(path):
    """Evict only this file, then query page residency without touching its data."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = ctypes.c_void_p
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.mincore.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    history = []
    try:
        with path.open('rb') as f:
            fd = f.fileno()
            size = os.fstat(fd).st_size
            page = os.sysconf('SC_PAGE_SIZE')
            pages = (size + page - 1) // page
            for attempt in range(1, 4):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                # PROT_NONE, MAP_SHARED: create a mapping, but never access its contents.
                addr = libc.mmap(None, size, 0, 1, fd, 0)
                if addr == ctypes.c_void_p(-1).value:
                    e = ctypes.get_errno(); raise OSError(e, os.strerror(e))
                try:
                    vec = (ctypes.c_ubyte * pages)()
                    if libc.mincore(addr, size, vec) != 0:
                        e = ctypes.get_errno(); raise OSError(e, os.strerror(e))
                    resident = sum(v & 1 for v in vec)
                finally:
                    libc.munmap(addr, size)
                history.append(resident)
                if resident == 0:
                    break
                if attempt < 3:
                    time.sleep(.15)
            return {'cold_verified': resident == 0, 'resident_pages': resident,
                    'file_pages': pages, 'page_size': page, 'eviction_attempts': history,
                    'cache_error': None}
    except (OSError, AttributeError, ValueError) as e:
        return {'cold_verified': False, 'resident_pages': None, 'file_pages': None,
                'page_size': None, 'eviction_attempts': history, 'cache_error': str(e)}


def timing(resp, key):
    value = resp.get('timings', {}).get(key)
    return value / 1000 if isinstance(value, (int, float)) and value >= 0 else None


COLS = ['tokens', 'saved_tokens', 'repeat', 'bytes', 'truncated',
        'server_save_s', 'save_api_s', 'fsync_s', 'save_total_s',
        'server_restore_s', 'restore_api_s', 'cold_verified', 'resident_pages',
        'file_pages', 'file_sha256', 'sha_matches_first', 'sha_matches_previous',
        'token_sha256', 'filename', 'error']


def run(args, directory, out, runid):
    base = args.url.rstrip('/')
    def call(route, data=None):
        return api(base, route, data, args.timeout)
    slots = call('/slots')
    if len(slots) != 1 or slots[0]['id'] != 0 or slots[0]['is_processing']:
        raise RuntimeError('Expected exactly one idle slot (0).')
    manifest = {'utc': utc(), 'repository': str(ROOT.parent), 'save_dir': str(directory),
                'sizes': args.sizes, 'server_ctx': SERVER_CTX, 'repeats': args.repeats,
                'slots_initial': slots, 'gpu_ids': args.gpus, 'interval_s': args.interval,
                'benchmark_sha256': sha_file(Path(__file__)),
                'cache_policy': 'fsync + SHA256 + erase + POSIX_FADV_DONTNEED + mincore',
                'power_policy': 'raw GPU telemetry only; no energy calculation',
                'final_verification_save': 'excluded from timed cycles'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows, checks = [], []
    def event(kind, **kwargs):
        with (out/'events.jsonl').open('a') as f:
            f.write(json.dumps({'utc': utc(), 't': time.monotonic(), 'event':kind, **kwargs}, ensure_ascii=False)+'\n')
    def printlog(msg):
        print(msg, flush=True)
        with (out/'benchmark.log').open('a') as f:
            f.write(utc()+' '+msg+'\n')
    def persist():
        (out/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
        (out/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
        with (out/'results.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction='ignore')
            w.writeheader(); w.writerows(rows)
    def fmt(x):
        return f'{x:.3f}s' if x is not None else 'N/A'
    printlog(f'Output: {out}')
    failures = []
    with Monitor(out/'telemetry.jsonl', args.gpus, args.interval) as mon:
        for n in args.sizes:
            name = f'kv_{n}.bin'
            path = directory/name
            hashes = []
            check = {'tokens':n, 'completed_cycles':0, 'all_sha256_match':None}
            checks.append(check)
            row = None
            try:
                source = ROOT/'contexts'/f'ctx_{n}.txt'
                tokens = call('/tokenize', {'content':source.read_text(), 'add_special':False, 'parse_special':False})['tokens']
                if len(tokens) < n:
                    raise RuntimeError(f'{source}: only {len(tokens)} tokens, need {n}')
                tokens = tokens[:n]
                token_json = json.dumps(tokens, separators=(',',':')).encode()
                token_sha = hashlib.sha256(token_json).hexdigest()
                (out/f'tokens_{n}.json').write_bytes(token_json)
                event('input', target=n, token_sha256=token_sha)
                call('/slots/0?action=erase', {})
                printlog(f'Prefill {n} tokens (once, n_predict=0)')
                resp = call('/completion', {'prompt':tokens,'n_predict':0,'stream':False,'id_slot':0,'cache_prompt':False,'temperature':0,'seed':12345})
                trunc = bool(resp.get('truncated'))
                check.update(truncated=trunc, tokens_evaluated=resp.get('tokens_evaluated'))
                event('prefill_status', target=n, truncated=trunc, tokens_evaluated=resp.get('tokens_evaluated'), tokens_predicted=resp.get('tokens_predicted'))
                if trunc or resp.get('tokens_evaluated') != n:
                    printlog(f'NOTE: requested={n}, evaluated={resp.get("tokens_evaluated")}, truncated={trunc}; continuing.')
                for rep in range(1, args.repeats+1):
                    row = {'tokens':n,'repeat':rep,'filename':name,'truncated':trunc,'token_sha256':token_sha}
                    rows.append(row)
                    event('save_begin', target=n, repeat=rep)
                    a = time.monotonic()
                    saved = call('/slots/0?action=save', {'filename':name})
                    b = time.monotonic()
                    size = path.stat().st_size
                    if size <= 0:
                        raise RuntimeError('Saved file is empty')
                    c = time.monotonic()
                    sync_file(path)
                    d = time.monotonic()
                    row.update(bytes=size, saved_tokens=saved.get('n_saved'),
                               server_save_s=timing(saved,'save_ms'),save_api_s=b-a,
                               fsync_s=d-c,save_total_s=d-a,t_save_start=a,t_save_api_end=b,t_fsync_end=d)
                    event('save_end', target=n, repeat=rep, response=saved, t_start=a, t_api_end=b, t_fsync_end=d)
                    digest = sha_file(path)
                    row.update(file_sha256=digest, sha_matches_first=not hashes or digest==hashes[0],
                               sha_matches_previous=None if not hashes else digest==hashes[-1])
                    hashes.append(digest)
                    call('/slots/0?action=erase', {})
                    cache = cold_file(path)
                    row.update(cache)
                    event('cache_eviction', target=n, repeat=rep, **cache)
                    if not cache['cold_verified']:
                        printlog(f'WARNING: cold read not verified: {cache}; restore still runs.')
                    event('restore_begin', target=n, repeat=rep)
                    e = time.monotonic()
                    restored = call('/slots/0?action=restore', {'filename':name})
                    f = time.monotonic()
                    row.update(server_restore_s=timing(restored,'restore_ms'),restore_api_s=f-e,
                               t_restore_start=e,t_restore_end=f)
                    event('restore_end', target=n, repeat=rep, response=restored,t_start=e,t_end=f)
                    path.unlink()
                    check['completed_cycles'] = rep
                    printlog(f'{n:>6} r{rep}: {size} B; save={fmt(row["server_save_s"])} '
                             f'API={fmt(b-a)} fsync={fmt(d-c)} total={fmt(d-a)} '
                             f'restore={fmt(row["server_restore_s"])} API={fmt(f-e)} '
                             f'cold={cache["cold_verified"]} SHA256={row["sha_matches_first"]}')
                    persist()
                    row = None
                # The last restore needs a subsequent save to verify its result.
                # Not a fourth timed cycle; no additional restore or prefill.
                event('verification_save_begin', target=n)
                call('/slots/0?action=save', {'filename':name})
                sync_file(path)
                final_digest = sha_file(path)
                path.unlink()
                check.update(first_sha256=hashes[0], cycle_sha256=hashes,
                             after_last_restore_sha256=final_digest,
                             all_sha256_match=all(h==hashes[0] for h in hashes+[final_digest]))
                event('verification', **check)
                printlog(f'{n}: SHA256 after all {args.repeats} restores: {check["all_sha256_match"]}')
            except Exception as exc:
                if row is not None:
                    row['error'] = str(exc)
                check['error'] = str(exc)
                failures.append(n)
                event('context_failed', target=n, error=repr(exc))
                printlog(f'{n}: ERROR: {exc}; continuing with next size.')
                # A failed API call may leave server work in flight. Do not remove
                # its file here; the launcher stops its own server before cleanup.
            finally:
                persist()
        event('telemetry_status', errors=mon.errors)
    printlog('Results: '+str(out/'results.csv'))
    printlog('FINISHED' if not failures else f'FINISHED WITH ERRORS: {failures}')
    if failures:
        raise RuntimeError(f'Incomplete contexts: {failures}; partial reports retained')
    return 0


def compare(a,b):
    def read(p):
        if p.is_dir(): p=p/'results.json'
        return json.loads(p.read_text())
    A,B = read(a),read(b)
    for n in sorted({r['tokens'] for r in A}|{r['tokens'] for r in B}):
        x,y = [[r for r in rows if r['tokens']==n and not r.get('error')] for rows in (A,B)]
        print(f'\n{n} tokens; stock / parallel (median seconds; stock / parallel ratio)')
        if len(x)!=SAVE_REPEATS or len(y)!=SAVE_REPEATS:
            print('Incomplete cycles; comparison skipped'); continue
        # No automatic launch-parameter comparison. Compare only the same actual payload.
        if len({(r.get('saved_tokens'),r.get('bytes')) for r in x+y})!=1:
            print('Different actual payload sizes; comparison skipped'); continue
        print(f'File bytes: {x[0]["bytes"]}')
        for k in ('server_save_s','save_api_s','fsync_s','save_total_s','server_restore_s','restore_api_s'):
            sets = [[r[k] for r in z if r.get(k) is not None and ("restore" not in k or r.get('cold_verified'))] for z in (x,y)]
            if not all(sets):
                print(f'{k}: N/A (missing or unverified cold read)'); continue
            u,v = map(statistics.median, sets)
            ratio = f'{u/v:.3f}x' if v>0 else 'N/A'
            print(f'{k}: {u:.4f} / {v:.4f} = {ratio}; n={len(sets[0])}/{len(sets[1])}')


def server_command(repo, directory):
    binary = repo/'build/bin/llama-server'
    models = Path('/mnt/pm981/models')
    return [str(binary),
            '-m', str(models/'Qwen3.6-35B-A3B-abliterated-v4-Q8_0-nomtp.gguf'),
            '--mmproj', str(models/'Qwen3.6-35B-A3B-mmproj-BF16.gguf'),
            '--spec-draft-model', str(models/'mtp-Qwen3.6-35B-A3B-Q8_0.gguf'),
            '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3',
            '--spec-draft-device', 'CUDA0,CUDA1', '--spec-draft-ngl', '999',
            '--host', '0.0.0.0', '--port', '8083', '-lv', '4',
            '-ngl', '999', '-c', str(SERVER_CTX), '-b', '4096', '-ub', '32',
            '-np', '1', '-ctk', 'f16', '-ctv', 'f16', '-sm', 'layer',
            '-ts', '4/4/8/8/8/8', '--no-warmup', '--metrics',
            '--slot-save-path', str(directory)+'/']


def git_info(repo, *args):
    try:
        return subprocess.check_output(['git', '-C', str(repo), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def launch(args):
    repo = ROOT.parent
    # Never use, kill or redirect an already running server.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('0.0.0.0', 8083))
        except OSError as e:
            raise RuntimeError('Port 8083 is unavailable. Stop the old test server (Ctrl+C in its terminal) before starting this benchmark.') from e
    cache_device = verify_storage()
    for n in args.sizes:
        if not (ROOT/'contexts'/f'ctx_{n}.txt').is_file():
            raise RuntimeError(f'Missing context source: {n}')
    reports = ROOT/'reports'
    reports.mkdir(exist_ok=True)
    runid = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    out = reports/('roundtrip_'+runid)
    out.mkdir()
    directory = CACHE_ROOT/('roundtrip_'+runid)
    directory.mkdir(mode=0o700)
    command = server_command(repo, directory)
    proc = None
    status = 'FAILED'
    try:
        binary = Path(command[0])
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise RuntimeError(f'Server executable missing: {binary}. Build this repository first.')
        for flag in ('-m', '--mmproj', '--spec-draft-model'):
            model = Path(command[command.index(flag)+1])
            if not model.is_file():
                raise RuntimeError(f'Model file missing: {model}')
        env = os.environ.copy()
        for key in ('LD_PRELOAD', 'TURBOPREFILL'):
            env.pop(key, None)
        env.update({'LLAMA_PARALLEL_CONTEXT_SAVE':'1',
                    'CUDA_VISIBLE_DEVICES':GPU_IDS,
                    'LD_LIBRARY_PATH':str(repo/'build/bin')})
        launch_info = {'utc':utc(), 'repository':str(repo),
                       'git_commit':git_info(repo,'rev-parse','HEAD'),
                       'git_tracked_status':git_info(repo,'status','--porcelain','--untracked-files=no'),
                       'server_binary_sha256':sha_file(binary),
                       'argv':command,
                       'environment':{k:env.get(k) for k in ('LD_PRELOAD','TURBOPREFILL','LLAMA_PARALLEL_CONTEXT_SAVE','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH')},
                       'sizes':args.sizes, 'repeats':args.repeats,
                       'api_timeout_s':args.timeout, 'startup_timeout_s':900,
                       'free_bytes_at_start':shutil.disk_usage(directory).free,
                       'cache_device':cache_device, 'cache_dir':str(directory),
                       'report_free_bytes_at_start':shutil.disk_usage(ROOT).free}
        (out/'server_launch.json').write_text(json.dumps(launch_info,indent=2)+'\n')
        print(f'Report: {out}', flush=True)
        print(f'Temporary cache: {directory} ({cache_device})', flush=True)
        print('Starting dedicated llama-server on port 8083; log: server.log', flush=True)
        with (out/'server.log').open('wb') as log:
            proc = subprocess.Popen(command, cwd=repo, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic()+900
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited ({proc.returncode}); see {out}/server.log')
                try:
                    if api(args.url, '/health', timeout=2).get('status')=='ok':
                        break
                except (OSError, RuntimeError, ValueError):
                    pass
                if time.monotonic() >= deadline:
                    raise RuntimeError('Server startup timeout; see server.log')
                time.sleep(1)
            print('Server ready. Running benchmark.', flush=True)
            run(args, directory, out, runid)
        status = 'OK'
    finally:
        # Stop only the process started here, BEFORE removing temporary files.
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            # This directory was created exclusively for this run.
            if proc is None or proc.poll() is not None:
                shutil.rmtree(directory)
            else:
                status = 'FAILED'
                raise RuntimeError(f'Server still alive; temporary cache retained: {directory}')
            (out/'status.json').write_text(json.dumps({'status':status,'utc':utc(),
                'temporary_cache_removed':not directory.exists(),
                'server_returncode':None if proc is None else proc.returncode},indent=2)+'\n')
            print(f'Report: {out}', flush=True)
    return 0


def main():
    p=argparse.ArgumentParser(description='Three-context NVMe round-trip benchmark with dedicated server and automatic cleanup.')
    p.add_argument('--compare',nargs=2,type=Path,metavar=('STOCK','PARALLEL'))
    args=p.parse_args()
    if args.compare:
        compare(*args.compare); return 0
    args.url='http://127.0.0.1:8083'
    args.sizes=ALL_SIZES.copy()
    args.repeats=SAVE_REPEATS
    args.gpus=GPU_IDS
    args.interval=.2
    args.timeout=10800
    return launch(args)

if __name__=='__main__':
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as e:
        print(f'ERROR: {e}',file=sys.stderr)
        sys.exit(1)
