import subprocess


def _parse(v):
    out = []
    for part in v.strip().split("."):
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def driver_version():
    ps = (
        "Get-PnpDevice | Where-Object { $_.FriendlyName -match 'NPU' } | "
        "ForEach-Object { (Get-PnpDeviceProperty -InstanceId $_.InstanceId "
        "-KeyName DEVPKEY_Device_DriverVersion).Data }"
    )
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[0] if lines else None


def driver_ok(minimum):
    current = driver_version()
    if not current:
        return False
    return _parse(current) >= _parse(minimum)
