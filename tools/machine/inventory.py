# SPDX-License-Identifier: Apache-2.0
"""Read-only local hardware inventory. No scheduler, network, or device changes."""
import argparse, json, os, platform, shutil, subprocess
from pathlib import Path


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def limit(path):
    value = read_text(path)
    return int(value) if value and value.isdecimal() else value


def inventory(root):
    memory = {}
    for line in (read_text('/proc/meminfo') or '').splitlines():
        key, _, value = line.partition(':')
        if key in ('MemTotal', 'MemAvailable'):
            memory[key] = value.strip()
    usage = shutil.disk_usage(root)
    gpu = {'status': 'nvidia-smi unavailable', 'rows': []}
    exe = shutil.which('nvidia-smi')
    if exe:
        try:
            result = subprocess.run([exe, '--query-gpu=index,name,uuid,memory.total,driver_version', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=False)
            gpu = {'status': 'observed' if result.returncode == 0 else 'query failed', 'rows': result.stdout.splitlines() if result.returncode == 0 else []}
        except (OSError, subprocess.TimeoutExpired):
            gpu = {'status': 'query failed or timed out', 'rows': []}
    return {'schema_version': 1, 'platform': platform.system(), 'machine': platform.machine(),
            'logical_cpus_visible': os.cpu_count(),
            'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            'host_memory': memory, 'cgroup_v2_root_memory_max': limit('/sys/fs/cgroup/memory.max'),
            'cgroup_v2_root_cpu_max': read_text('/sys/fs/cgroup/cpu.max'),
            'filesystem': {'total_bytes': usage.total, 'free_bytes': usage.free},
            'gpu': gpu, 'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'),
            'limitations': ['Inventory only, not a benchmark or authorization.', 'Root cgroup limits may not reflect the effective nested job limit.', 'GPU rows do not establish scheduler allocation, usable VRAM or multi-node topology.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.', help='Existing local filesystem path to inspect')
    parser.add_argument('--out', required=True, help='Private output JSON path')
    args = parser.parse_args()
    report = inventory(args.root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(out)


if __name__ == '__main__':
    main()
