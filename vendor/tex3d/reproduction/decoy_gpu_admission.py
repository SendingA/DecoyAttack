"""Read-only physical-GPU admission for decoy launchers (standard library only).

admit_gpu(3) preserves run_decoy_exact.gpu_guard's exclusive-idle policy.
admit_gpu(3, allow_shared=True, expected_uuid=previous_uuid) explicitly permits
other processes when at least 32768 MiB is free. The returned observation is not
a memory reservation; callers should check immediately before starting a stage.
This module never signals processes or changes GPU state.
"""
import datetime
import re
import subprocess


SHARED_MIN_FREE_MIB = 32768
QUERY_TIMEOUT_SECONDS = 15
_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_UNSIGNED_INTEGER = re.compile(r"[0-9]+")


class GPUAdmissionError(RuntimeError):
    """The requested GPU cannot be admitted from valid, matching evidence."""


def _gpu_index(gpu):
    if type(gpu) is not int or gpu < 0:
        raise GPUAdmissionError("Physical GPU index must be a nonnegative integer")
    return gpu


def _uuid(value, label):
    if not isinstance(value, str) or _UUID.fullmatch(value) is None:
        raise GPUAdmissionError(f"{label} is not a full physical GPU UUID")
    return value.lower()


def _integer(value, label):
    if _UNSIGNED_INTEGER.fullmatch(value) is None:
        raise GPUAdmissionError(f"Invalid {label}: require a nonnegative integer, not NaN/N/A")
    return int(value)


def query_gpu(gpu, *, expected_uuid=None):
    """Return one validated physical-GPU observation, or raise GPUAdmissionError."""
    _gpu_index(gpu)
    expected = None if expected_uuid is None else _uuid(expected_uuid, "Expected UUID")
    command = ["nvidia-smi", "-i", str(gpu),
               "--query-gpu=index,uuid,memory.total,memory.free,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.PIPE,
                                         timeout=QUERY_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        raise GPUAdmissionError(f"GPU {gpu} query failed: {type(error).__name__}") from error
    if not isinstance(output, str):
        raise GPUAdmissionError("GPU query did not return text")
    rows = output.strip().splitlines()
    if len(rows) != 1:
        raise GPUAdmissionError("GPU query must return exactly one physical GPU")
    fields = [part.strip() for part in rows[0].split(",")]
    if len(fields) != 6:
        raise GPUAdmissionError("GPU query has missing or unexpected columns")
    index, uuid, total, free, used, utilization = fields
    if _integer(index, "GPU index") != gpu:
        raise GPUAdmissionError("GPU query returned a different physical index")
    normalized_uuid = _uuid(uuid, "Observed UUID")
    if expected is not None and normalized_uuid != expected:
        raise GPUAdmissionError("Physical GPU UUID differs from the expected device")
    total, free, used, utilization = [_integer(value, name) for value, name in
        ((total, "total memory"), (free, "free memory"), (used, "used memory"), (utilization, "utilization"))]
    # Drivers can reserve memory outside used/free, and MiB fields are rounded.
    if total <= 0 or free > total or used > total or free + used > total + 2 or utilization > 100:
        raise GPUAdmissionError("GPU query reported inconsistent memory or utilization values")
    return {"physical_gpu": gpu, "gpu_uuid": uuid, "memory_total_mib": total,
            "memory_free_mib": free, "memory_used_mib": used,
            "utilization_percent": utilization,
            "observed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}


def admit_gpu(gpu, *, allow_shared=False, expected_uuid=None):
    """Validate the selected GPU and return an admission record.

    Shared access requires the literal boolean True and free memory >=32768 MiB.
    The default calls the existing exclusive guard and checks its UUID against a
    fresh validated observation. Neither policy selects another GPU or touches
    existing processes. All query, identity and guard failures reject admission.
    """
    if type(allow_shared) is not bool:
        raise GPUAdmissionError("allow_shared must be an explicit boolean")
    observation = query_gpu(gpu, expected_uuid=expected_uuid)
    if allow_shared:
        if observation["memory_free_mib"] < SHARED_MIN_FREE_MIB:
            raise GPUAdmissionError(f"GPU {gpu} has less than {SHARED_MIN_FREE_MIB} MiB free")
        mode = "shared_free_memory"
    else:
        # Lazy import keeps the shared policy independent of the runner.
        import run_decoy_exact as base
        try:
            guarded_uuid = base.gpu_guard(gpu)
        except Exception as error:
            raise GPUAdmissionError(f"GPU {gpu} failed the exclusive idle guard: {type(error).__name__}") from error
        if _uuid(guarded_uuid, "Guard UUID") != _uuid(observation["gpu_uuid"], "Observed UUID"):
            raise GPUAdmissionError("GPU UUID changed between observation and exclusive guard")
        observation = query_gpu(gpu, expected_uuid=guarded_uuid)
        if observation["memory_used_mib"] >= 500 or observation["utilization_percent"] >= 10:
            raise GPUAdmissionError("GPU became occupied after the exclusive idle guard")
        mode = "exclusive_idle"
    observation.update(admitted=True, admission_mode=mode, allow_shared=allow_shared,
        minimum_free_memory_mib=SHARED_MIN_FREE_MIB if allow_shared else None,
        exclusive_guard="run_decoy_exact.gpu_guard" if not allow_shared else None,
        observation_is_reservation=False)
    return observation
