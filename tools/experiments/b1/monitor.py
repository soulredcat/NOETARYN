# SPDX-License-Identifier: Apache-2.0
"""Private resource telemetry, declared limits and training event validation."""

import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from job import JobError


def append_json(path, value):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(value, allow_nan=False) + "\n")
        log.flush()
        os.fsync(log.fileno())


def smi(device, query, fields):
    output = subprocess.check_output(["nvidia-smi", "-i", str(device), f"--query-{query}={fields}",
                                      "--format=csv,noheader,nounits"], text=True, timeout=5)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def kib_values(path, fields):
    values = {}
    for line in path.read_text().splitlines():
        name, _, value = line.partition(":")
        if name in fields:
            values[name] = int(value.split()[0]) * 1024
    return values


def resource_sample(job, pid):
    device = job.limits["gpu_device"]
    row, = smi(device, "gpu", "utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw,"
               "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,gpu_recovery_action")
    compute = smi(device, "compute-apps", "pid,used_gpu_memory")
    proc_vram = sum(int(row[1]) for row in compute if len(row) == 2 and row[0] == str(pid)) * 1024**2
    mem = kib_values(Path("/proc/meminfo"), {"MemAvailable"})
    status = kib_values(Path(f"/proc/{pid}/status"), {"VmRSS", "VmHWM"})
    ticks = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {"unix_time": time.time(), "pid": pid, "gpu_utilization_percent": int(row[0]),
            "device_vram_bytes": int(row[1]) * 1024**2, "device_vram_free_bytes": int(row[2]) * 1024**2,
            "temperature_c": int(row[3]), "power_watts": float(row[4]), "thermal_slowdown": row[5],
            "power_brake": row[6], "gpu_recovery_action": row[7], "process_vram_bytes": proc_vram,
            "rss_bytes": status.get("VmRSS", 0), "peak_rss_bytes": status.get("VmHWM", 0),
            "host_available_bytes": mem["MemAvailable"], "disk_available_bytes": shutil.disk_usage(job.private).free,
            "process_cpu_seconds": (int(ticks[11]) + int(ticks[12])) / os.sysconf("SC_CLK_TCK")}


def limit_violation(sample, limits):
    if sample["temperature_c"] >= limits["max_temperature_c"]:
        return "GPU temperature reached the registered limit"
    if sample["thermal_slowdown"] != "Not Active" or sample["power_brake"] != "Not Active":
        return "GPU reported hardware thermal or power-brake slowdown"
    if sample["gpu_recovery_action"] != "None":
        return "GPU driver reported a recovery action"
    if sample["host_available_bytes"] < limits["min_host_available_bytes"]:
        return "host available memory fell below the registered reserve"
    if sample["disk_available_bytes"] < limits["min_disk_available_bytes"]:
        return "disk available space fell below the registered reserve"
    return None


def get_events(job, *, recover=False):
    if not job.log.exists():
        return []
    data = job.log.read_bytes()
    if data and not data.endswith(b"\n"):
        end = data.rfind(b"\n") + 1
        if recover:
            with (job.artifacts / "partial-log-tails.bin").open("ab") as archive:
                archive.write(data[end:] + b"\n")
                archive.flush()
                os.fsync(archive.fileno())
            with job.log.open("r+b") as log:
                log.truncate(end)
                os.fsync(log.fileno())
        data = data[:end]
    events = [json.loads(line) for line in data.splitlines()]
    for event in events:
        step = event["step"]
        if not isinstance(step, int) or not 0 < step <= job.steps:
            raise JobError("training event step is outside the registered schedule")
        kind = event["event"]
        if kind == "step":
            values = [event[key] for key in ("loss", "grad_norm", "lr", "tokens_per_second")]
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
                raise JobError("invalid training metric")
        elif kind == "valid":
            m = event["english_valid"]
            if not isinstance(m["bits_per_byte"], (int, float)) or not math.isfinite(m["bits_per_byte"]) or m["bits_per_byte"] < 0 or m["documents"] <= 0 or m["bytes"] <= 0:
                raise JobError("invalid validation metric")
        elif kind == "checkpoint":
            digest = event["sha256"]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise JobError("invalid checkpoint identity")
        else:
            raise JobError("unknown training event")
    return events


def last_event(events, kind):
    return next((e for e in reversed(events) if e["event"] == kind), None)
