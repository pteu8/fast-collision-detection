"""Pinned CUDA A/B runner for PR #91. Python standard library only.

Run in a fresh Colab NVIDIA GPU runtime. No results are bundled or fabricated.
The high experiment changes ONLY endpoint candidate count (3 -> 4), retaining
two virtual candidates, existing reverse scatter, scenes, oracle and scheduling.
The fast experiment compares pinned upstream with the rebased PR.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics as stats
import subprocess
import sys
import traceback

UPSTREAM = '00eea72c0f2327bb12c80460e0d2adcd00908d68'
PR_HEAD = '2489f03b1b2cf73e79daba72d57f7999d8921052'
REPO = 'https://github.com/pteu8/fast-collision-detection.git'
CUDA = 'cuda/src/meshlet_knn.cu'
FAST = 'meshlet-knn (s=6)'
HIGH = 'meshlet-knn (s=6, high)'
ROOT = None

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one source anchor: {old!r}')
    return text.replace(old, new, 1)

def high4_source(text):
    text = replace_once(text, 'constexpr uint32_t MAX_FJ = HIGH_RECALL ? 3u : 4u;',
                        'constexpr uint32_t MAX_FJ = 4u;')
    text = replace_once(text, 'const uint32_t fLim = (HIGH_RECALL && qi < 2u) ? 3u : 2u;',
                        'const uint32_t fLim = (HIGH_RECALL && qi < 2u) ? 4u : 2u;')
    text = replace_once(text, '''const uint32_t fSlot = (HIGH_RECALL
                            ? ((fj == 0u) ? raw.x : ((fj == 1u) ? raw.y : (evenStep ? raw.z : raw.w)))
                            : msLane4(raw, fj)) & MS_ID_MASK;''',
                        'const uint32_t fSlot = msLane4(raw, fj) & MS_ID_MASK;')
    return replace_once(text,
        "// Preserve high-recall's rotating third endpoint face and top-2 virtual faces.",
        '// Experimental high-recall: four endpoint faces, still top-2 virtual faces.')

def focused_source(text, label):
    # Copy only the algorithm list; all original scene/oracle/scoring code remains.
    pattern = r'    std::vector<AlgoSpec> algoSpecs = \{\n(.*?)\n    \};'
    matches = list(re.finditer(pattern, text, flags=re.S))
    if len(matches) != 1:
        raise ValueError('Unexpected benchmark algorithm-list layout')
    m = matches[0]
    lines = [line for line in m.group(1).splitlines() if f'"{label}"' in line]
    if len(lines) != 1:
        raise ValueError(f'Expected one benchmark entry for {label}')
    return text[:m.start(1)] + lines[0] + text[m.end(1):]

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def library_env(base, build):
    # Colab may require inherited driver/compatibility paths and preload hooks.
    # Select this arm's FCD library first, then retain the working host environment.
    env = dict(base)
    inherited = env.get('LD_LIBRARY_PATH', '')
    env['LD_LIBRARY_PATH'] = str(build) + (os.pathsep + inherited if inherited else '')
    return env

def cuda_probe(runtime, env, log):
    code = '''import ctypes as C, sys
cuda = C.CDLL(sys.argv[1])
cuda.cudaSetDevice.argtypes = [C.c_int]
cuda.cudaSetDevice.restype = C.c_int
cuda.cudaGetErrorString.argtypes = [C.c_int]
cuda.cudaGetErrorString.restype = C.c_char_p
rc = cuda.cudaSetDevice(0)
print('cudaSetDevice:', rc, cuda.cudaGetErrorString(rc).decode(), flush=True)
from pathlib import Path
for line in Path('/proc/self/maps').read_text().splitlines():
    if 'libcuda' in line: print(line)
sys.exit(0 if rc == 0 else 1)
'''
    run([sys.executable, '-c', code, str(runtime)], env=env, log=log)

def verify_reused_build(repo, record, revision):
    if record.get('revision') != revision:
        raise ValueError('Cached build revision mismatch')
    paths = {'cuda_sha256': CUDA, 'main_sha256': 'cuda/bench/main.cpp',
        'focused_sha256': 'cuda/bench/reuse4_focused.cpp',
        'oracle_sha256': 'cuda/bench/oracle.hpp', 'scenes_sha256': 'bench/scenes.hpp',
        'build_script_sha256': 'scripts/build_cuda.sh',
        'binary_sha256': '.build/cuda/fcd-bench-focused',
        'library_sha256': '.build/cuda/libFastCollisionCUDA.so'}
    for key, path in paths.items():
        if sha(repo / path) != record.get(key):
            raise ValueError(f'Cached build changed: {key}')

def run(cmd, cwd=None, log=None, env=None):
    print('>', ' '.join(map(str, cmd)), flush=True)
    if log:
        with Path(log).open('w') as out:
            proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT)
        if proc.returncode:
            print(Path(log).read_text(errors='replace')[-6000:])
            raise RuntimeError(f'Command failed ({proc.returncode}); see {log}')
        return Path(log).read_text(errors='replace')
    return subprocess.check_output(cmd, cwd=cwd, env=env, text=True, stderr=subprocess.STDOUT)

def telemetry(path):
    # Full nvidia-smi query avoids assuming support for optional field names.
    run(['nvidia-smi', '-q'], log=path)

def checked_result(path, label, device=None, expected_scenes=None, focused=True):
    data = json.loads(Path(path).read_text())
    if not isinstance(data.get('device'), str) or not data['device']:
        raise ValueError('Missing GPU identity')
    if device is not None and data['device'] != device:
        raise ValueError('GPU changed during experiment')
    scenes = data['scenes']
    names = [s['name'] for s in scenes]
    if len(names) != 12 or len(set(names)) != 12:
        raise ValueError('Expected exactly 12 unique Suite v3 scenes')
    if expected_scenes is not None and names != expected_scenes:
        raise ValueError('Scene list/order changed')
    rows = []
    for scene in scenes:
        rows_here = scene['results']
        selected = [r for r in rows_here if r['backend'] == label]
        if len(selected) != 1 or (focused and len(rows_here) != 1):
            raise ValueError('Unexpected backend selection')
        for r in rows_here:
            for key in ['gpu_ms', 'vt_crit', 'ee_crit', 'vt_top4', 'ee_top4', 'bloat', 'invalid']:
                value = r[key]
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError(f'Invalid {key} in {scene["name"]}')
            if r['gpu_ms'] <= 0 or r['invalid'] != 0 or not 0 <= r['bloat'] <= 2.5:
                raise ValueError(f'Invalid output/timing/bloat in {scene["name"]}: {r}')
            if any(not 0 <= r[k] <= 100 for k in ['vt_crit', 'ee_crit', 'vt_top4', 'ee_top4']):
                raise ValueError('Recall outside [0,100]')
        rows.append(selected[0])
    summary = [r for r in data['summary'] if r['backend'] == label]
    if len(summary) != 1 or summary[0]['status'] == 'FAIL' or summary[0]['invalid'] != 0:
        raise ValueError('Invalid/missing summary')
    if abs(sum(r['gpu_ms'] for r in rows)-summary[0]['sum_gpu_ms']) > .002:
        raise ValueError('Summary timing does not match scene timings')
    return data, rows

def paired_ci(a, b):
    # Resample complete A/B pairs; descriptive bootstrap, not a hardware guarantee.
    rng = random.Random(91)
    ratios = []
    for _ in range(10000):
        ids = [rng.randrange(len(a)) for _ in a]
        ratios.append(100 * (sum(b[i] for i in ids) / sum(a[i] for i in ids) - 1))
    ratios.sort()
    return [ratios[249], ratios[9749]]

def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment', choices=['high', 'fast'], default='high')
    ap.add_argument('--pairs', type=int, default=6)
    ap.add_argument('--output', type=Path, default=Path('/content/reuse4_runs'))
    ap.add_argument('--official', action='store_true', help='Also run unchanged full official harness for each arm')
    ap.add_argument('--reuse-builds', type=Path, help='Verify and reuse both builds from a previous run; all measurements restart')
    args = ap.parse_args()
    if args.pairs < 6 or args.pairs % 2:
        ap.error('--pairs must be an even number >= 6 for balanced AB/BA order')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    ROOT = args.output.resolve() / f'{args.experiment}-{stamp}'
    ROOT.mkdir(parents=True, exist_ok=False)
    sources = ROOT / 'sources'
    sources.mkdir()
    logs = ROOT / 'logs'
    logs.mkdir()
    raw = ROOT / 'raw'
    raw.mkdir()
    manifest = {'status': 'running', 'started_utc': stamp, 'experiment': args.experiment,
                'pairs': args.pairs, 'upstream': UPSTREAM, 'pr_head': PR_HEAD,
                'python': sys.version, 'platform': platform.platform(),
                'policy': 'One full-suite warm-up per arm excluded; balanced AB/BA pairs; no scene/oracle changes.',
                'runner_sha256': sha(__file__), 'arms': {}, 'runs': []}
    manifest_path = ROOT / 'manifest.json'
    dump(manifest_path, manifest)
    shutil.copy2(__file__, ROOT / 'runner.py')
    try:
        for tool in ['git', 'nvcc', 'nvidia-smi', 'bash', 'ldd']:
            if not shutil.which(tool):
                raise RuntimeError(f'Missing {tool}; select a Colab NVIDIA GPU runtime')
        telemetry(logs / 'gpu-initial.txt')
        run(['nvcc', '--version'], log=logs / 'nvcc.txt')
        run(['g++', '--version'], log=logs / 'compiler.txt')
        cap = run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader']).splitlines()[0].strip()
        if not re.fullmatch(r'\d+\.\d+', cap):
            raise ValueError('Unrecognized compute capability')
        env = os.environ.copy()
        env['FCD_CUDA_ARCH'] = 'sm_' + cap.replace('.', '')
        manifest['cuda_arch'] = env['FCD_CUDA_ARCH']
        manifest['loader_environment'] = {k: env.get(k) for k in
            ['LD_LIBRARY_PATH', 'LD_PRELOAD', 'CUDA_VISIBLE_DEVICES']}
        toolkit = Path(shutil.which('nvcc')).resolve().parent.parent
        runtime = toolkit / 'lib64/libcudart.so'
        if not runtime.exists():
            runtime = toolkit / 'targets/x86_64-linux/lib/libcudart.so'
        if not runtime.exists():
            raise RuntimeError('Cannot locate toolkit CUDA runtime for preflight')
        cuda_probe(runtime, env, logs / 'cuda-preflight.txt')
        reuse = None
        if args.reuse_builds:
            reuse = json.loads((args.reuse_builds / 'manifest.json').read_text())
            for key, value in [('experiment', args.experiment), ('upstream', UPSTREAM), ('pr_head', PR_HEAD)]:
                if reuse.get(key) != value:
                    raise ValueError(f'Previous run mismatch: {key}')
            if args.official:
                raise ValueError('Reuse supports focused runs only; official binaries were not hashed in the original manifest')
            manifest['reused_builds_from'] = str(args.reuse_builds.resolve())
            shutil.copy2(args.reuse_builds / 'manifest.json', ROOT / 'previous-manifest.json')
        label = HIGH if args.experiment == 'high' else FAST
        arms = [('A', PR_HEAD if args.experiment == 'high' else UPSTREAM), ('B', PR_HEAD)]
        for arm, revision in arms:
            repo = (args.reuse_builds.resolve() / 'sources' / arm) if reuse else sources / arm
            if reuse:
                verify_reused_build(repo, reuse['arms'][arm], revision)
                print(f'Reusing verified build {arm}; no compilation.', flush=True)
            else:
                run(['git', 'clone', '--quiet', '--no-checkout', REPO, str(repo)], log=logs / f'{arm}-clone.txt')
                run(['git', 'checkout', '--detach', revision], cwd=repo, log=logs / f'{arm}-checkout.txt')
            if run(['git', 'rev-parse', 'HEAD'], cwd=repo).strip() != revision:
                raise ValueError('Revision mismatch')
            if not reuse and args.experiment == 'high' and arm == 'B':
                src = repo / CUDA
                src.write_text(high4_source(src.read_text()))
            # Record the precise experimental patch before making the untracked harness copy.
            patch = run(['git', 'diff', '--', CUDA], cwd=repo)
            (ROOT / f'{arm}-algorithm.patch').write_text(patch)
            changed = run(['git', 'diff', '--name-only'], cwd=repo).splitlines()
            expected = [CUDA] if args.experiment == 'high' and arm == 'B' else []
            if changed != expected:
                raise ValueError('Unexpected experimental source changes')
            original = repo / 'cuda/bench/main.cpp'
            focused = repo / 'cuda/bench/reuse4_focused.cpp'
            expected_focused = focused_source(original.read_text(), label)
            if reuse:
                if focused.read_text() != expected_focused:
                    raise ValueError('Cached focused harness differs from expected')
            else:
                focused.write_text(expected_focused)
            manifest['arms'][arm] = {'revision': revision, 'cuda_sha256': sha(repo / CUDA),
                'main_sha256': sha(original), 'focused_sha256': sha(focused),
                'oracle_sha256': sha(repo / 'cuda/bench/oracle.hpp'),
                'scenes_sha256': sha(repo / 'bench/scenes.hpp'),
                'build_script_sha256': sha(repo / 'scripts/build_cuda.sh')}
            binary = repo / '.build/cuda/fcd-bench-focused'
            if not reuse:
                run(['bash', 'scripts/build_cuda.sh'], cwd=repo, log=logs / f'{arm}-build.txt', env=env)
                run(['nvcc', '-std=c++17', '-O3', '--cudart', 'shared', '-Wno-deprecated-gpu-targets',
                     '-Iinclude', '-Icuda/include', '-Icore/include', '-Icore/src', '-Icuda/src', '-Icuda/bench',
                     'cuda/bench/reuse4_focused.cpp', 'core/src/collision_mesh.cpp',
                     '-L.build/cuda', '-Xlinker', '-rpath,$ORIGIN', '-lFastCollisionCUDA', '-o', str(binary)],
                    cwd=repo, log=logs / f'{arm}-focused-build.txt', env=env)
            arm_env = library_env(env, binary.parent)
            linked = run(['ldd', str(binary)], env=arm_env, log=logs / f'{arm}-ldd.txt')
            match = re.search(r'libFastCollisionCUDA\.so\s+=>\s+(\S+)', linked)
            if not match or Path(match.group(1)).resolve() != (binary.parent / 'libFastCollisionCUDA.so').resolve():
                raise RuntimeError('Benchmark linked to the wrong library')
            runtime_match = re.search(r'libcudart\.so[^\s]*\s+=>\s+(\S+)', linked)
            if not runtime_match:
                raise RuntimeError('Cannot identify linked CUDA runtime')
            cuda_probe(runtime_match.group(1), arm_env, logs / f'{arm}-cuda-preflight.txt')
            manifest['arms'][arm].update(binary_sha256=sha(binary),
                library_sha256=sha(binary.parent / 'libFastCollisionCUDA.so'))
        for key in ['main_sha256', 'focused_sha256', 'oracle_sha256', 'scenes_sha256', 'build_script_sha256']:
            if manifest['arms']['A'][key] != manifest['arms']['B'][key]:
                raise ValueError(f'A/B control mismatch: {key}')
        device = None
        names = None
        measured = {'A': [], 'B': []}
        def benchmark(arm, tag, official=False):
            nonlocal device, names
            repo = (args.reuse_builds.resolve() / 'sources' / arm) if reuse else sources / arm
            build = repo / '.build/cuda'
            binary = build / ('fcd-bench-cuda' if official else 'fcd-bench-focused')
            telemetry(logs / f'{tag}-{arm}-gpu-before.txt')
            output = raw / f'{tag}-{arm}.json'
            record = {'arm': arm, 'tag': tag, 'official': official,
                      'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'status': 'running'}
            manifest['runs'].append(record)
            dump(manifest_path, manifest)
            run([str(binary), '--device-only', '--device', '0', '--json', str(output)],
                cwd=repo, env=library_env(env, build), log=logs / f'{tag}-{arm}.txt')
            data, rows = checked_result(output, label, device, names, focused=not official)
            device = data['device']
            names = [s['name'] for s in data['scenes']]
            record.update(status='complete', finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                          json_sha256=sha(output))
            telemetry(logs / f'{tag}-{arm}-gpu-after.txt')
            dump(manifest_path, manifest)
            return rows
        for arm in ['A', 'B']:
            benchmark(arm, 'warmup')
        for pair in range(1, args.pairs + 1):
            for arm in (['A', 'B'] if pair % 2 else ['B', 'A']):
                measured[arm].append(benchmark(arm, f'pair-{pair:02d}'))
        times = {arm: [sum(r['gpu_ms'] for r in rows) for rows in measured[arm]] for arm in measured}
        overhead = [100*(b/a-1) for a,b in zip(times['A'], times['B'])]
        report = {'experiment': args.experiment, 'device': device, 'pairs': args.pairs,
            'arm_A': 'high-recall 3 endpoint / 2 virtual' if args.experiment == 'high' else 'upstream fast 2 candidates',
            'arm_B': 'high-recall 4 endpoint / 2 virtual' if args.experiment == 'high' else 'PR fast 4 candidates',
            'time_definition': 'Sum of per-scene median-of-3 GPU timings; warm-up runs excluded',
            'sum_gpu_ms_by_pair': times, 'paired_overhead_percent': overhead,
            'ratio_of_means_overhead_percent': 100*(stats.mean(times['B'])/stats.mean(times['A'])-1),
            'ratio_of_medians_overhead_percent': 100*(stats.median(times['B'])/stats.median(times['A'])-1),
            'median_paired_overhead_percent': stats.median(overhead),
            'paired_bootstrap_95pct_interval_percent': paired_ci(times['A'], times['B']),
            'uncertainty_note': 'Small same-session sample; interval does not capture between-session/GPU variation.',
            'scene_means': [], 'aggregate_means': {}}
        metrics = ['vt_crit', 'ee_crit', 'vt_top4', 'ee_top4', 'bloat', 'invalid']
        for idx, name in enumerate(names):
            row = {'name': name}
            for arm in measured:
                row[arm] = {k: stats.mean(run_rows[idx][k] for run_rows in measured[arm]) for k in metrics}
            row['B_minus_A'] = {k: row['B'][k]-row['A'][k] for k in metrics}
            report['scene_means'].append(row)
        for arm in measured:
            report['aggregate_means'][arm] = {k: stats.mean(row[arm][k] for row in report['scene_means']) for k in metrics}
        if args.official:
            for arm in ['A', 'B']:
                benchmark(arm, 'official', official=True)
        dump(ROOT / 'summary.json', report)
        manifest.update(status='complete', device=device, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        print(json.dumps(report, indent=2))
    except BaseException as exc:
        manifest.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        dump(manifest_path, manifest)
        # Preserve logs, raw JSON, exact patches, runner, environment and manifest even on failure.
        # Exclude large source/build trees from the download; their identities are pinned/hashed.
        import zipfile
        archive = ROOT.with_suffix('.zip')
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for path in sorted(ROOT.rglob('*')):
                if path.is_file() and 'sources' not in path.relative_to(ROOT).parts:
                    z.write(path, path.relative_to(ROOT))
        print(f'ARTIFACT_ZIP={archive}', flush=True)
        print(f'RUN_STATUS={manifest["status"]}', flush=True)

if __name__ == '__main__':
    main()

