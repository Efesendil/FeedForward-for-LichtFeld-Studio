# SPDX-FileCopyrightText: 2026 FeedForward contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Install and launch NVIDIA's Linux-only cuVSLAM wheel. Uses WSL2 on Windows.

Packages are resolved and downloaded on the host with LichtFeld's bundled uv,
checked, then streamed into the Linux home folder. The distribution only needs
its stock Python. Nothing is installed with administrator rights.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import urllib.error
import urllib.request

VERSION = "17.0.1"
RELEASE = f"https://github.com/nvidia-isaac/cuVSLAM/releases/download/v{VERSION}/"
# (CUDA major, Python tag): file name and SHA-256 from the GitHub release.
WHEELS = {
    ("cu12", "cp310"): ("cp310-cp310-manylinux_2_35", "c4fac1e9f577c2bfe8160a9595ce8f8c8b44b98308344bffd991925821599cc1"),
    ("cu12", "cp312"): ("cp312-abi3-manylinux_2_39", "a02e41dae6e2b6547a0cad81ff59743e5224a8f23d0c4fd42fac095e4a37ac2b"),
    ("cu13", "cp310"): ("cp310-cp310-manylinux_2_35", "1d677ab55809820d72b4b3f8b163071b9b89c217e9a3213fd047efafbe5e61f1"),
    ("cu13", "cp312"): ("cp312-abi3-manylinux_2_39", "dba2079a3e013b6bb37d8c9965e4beb42007282f33863815d69689568f820ed1"),
}
TOOLKIT = {"cu12": "12.6.3", "cu13": "13.2.0"}
DISTRO_ENV = "FEEDFORWARD_WSL_DISTRO"
WSL_HELP = ("cuVSLAM runs on Linux only, so on Windows it needs WSL2. Open PowerShell as administrator, run "
            "\"wsl --install -d Ubuntu-24.04\", restart, open Ubuntu once to create your user, then retry.")
# The program follows on stdin. Avoids quoting and path translation through wsl.exe.
LOADER = "import sys;exec(sys.stdin.buffer.read(int(sys.argv[1])))"

PROBE = """
import json, os, platform, sys
print(json.dumps(dict(
    python=list(sys.version_info[:2]), libc=platform.libc_ver()[1], machine=platform.machine(),
    gpu=any(os.path.exists(p) for p in ("/dev/dxg", "/dev/nvidiactl", "/proc/driver/nvidia/version")))))
"""

UNPACK = """
import os, shutil, sys, tarfile
root = os.path.expanduser(sys.argv[2])
stage = root + ".partial"
shutil.rmtree(stage, ignore_errors=True)
os.makedirs(stage)
options = dict(filter="data") if hasattr(tarfile, "data_filter") else {}
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
    archive.extractall(stage, **options)
if not os.path.isfile(os.path.join(stage, ".complete")):
    sys.exit("Incomplete transfer")
shutil.rmtree(root, ignore_errors=True)
os.rename(stage, root)
"""


def marker():
    return Path.home() / ".lichtfeld/feedforward/envs/cuvslam-tracker.json"


def installed():
    """Return the recorded installation when it matches this release. Never launches WSL."""
    try:
        record = json.loads(marker().read_text(encoding="utf8"))
        if (record["version"] == VERSION and isinstance(record["root"], str)
                and isinstance(record["distro"], str) and bool(record["distro"]) == (os.name == "nt")):
            return record
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def command(distro, *args):
    prefix = ["wsl.exe", "-d", distro, "--exec"] if distro else []
    return [*prefix, "python3", *args]


def program(distro, source, *args):
    """Command and stdin preamble for a self-contained Linux Python program."""
    data = source.encode("utf8")
    return command(distro, "-I", "-u", "-c", LOADER, str(len(data)), *args), data


def _flags():
    return dict(creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _text(raw):
    # wsl.exe prints its own messages as UTF-16 unless WSL_UTF8 is honored.
    return raw.removeprefix(b"\xff\xfe").replace(b"\0", b"").decode("utf8", "replace").lstrip("\ufeff").strip()


def find_distro():
    if os.name != "nt":
        return ""
    if not shutil.which("wsl.exe"):
        raise RuntimeError(WSL_HELP)
    try:
        listing = subprocess.run(["wsl.exe", "--list", "--quiet"], capture_output=True, timeout=30,
                                 env=dict(os.environ, WSL_UTF8="1"), **_flags())
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("WSL did not respond. Run \"wsl --shutdown\" in PowerShell and retry.") from None
    names = [n.strip() for n in _text(listing.stdout).splitlines()] if not listing.returncode else []
    names = [n for n in names if n and not n.lower().startswith("docker-desktop")]
    choice = os.getenv(DISTRO_ENV, "").strip()
    if choice:
        if choice not in names:
            raise RuntimeError(f"{DISTRO_ENV} names {choice}, which is not an installed WSL distribution.")
        return choice
    if not names:
        raise RuntimeError(WSL_HELP)
    # Prefer a release with matching wheels over an older default distribution.
    return next((n for n in names if n.startswith("Ubuntu-24.04")), names[0])


def probe(distro):
    where = f"WSL distribution {distro}" if distro else "This Linux system"
    cmd, data = program(distro, PROBE)
    try:
        result = subprocess.run(cmd, input=data, capture_output=True, timeout=90, **_flags())
        info = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{where} did not respond. Retry after restarting it.") from None
    except (OSError, ValueError):
        raise RuntimeError(f"{where} has no working python3. Use Ubuntu 24.04.") from None
    if info["machine"] != "x86_64":
        raise RuntimeError("This plugin installs cuVSLAM on x86_64 only.")
    if not info["gpu"]:
        raise RuntimeError(f"{where} cannot see an NVIDIA GPU." + (
            " Convert it with \"wsl --set-version " + distro + " 2\" and update the Windows NVIDIA driver."
            if distro else " Install the NVIDIA driver."))
    return info


def python_tag(info):
    version, libc = tuple(info["python"]), tuple(int(n) for n in info["libc"].split(".")[:2])
    if version >= (3, 12) and libc >= (2, 39):
        return "cp312"
    if version == (3, 10) and libc >= (2, 35):
        return "cp310"
    raise RuntimeError(
        f"No cuVSLAM wheel fits Python {version[0]}.{version[1]} with glibc {info['libc']}. Use Ubuntu 24.04 or 22.04.")


def cuda_tag(report):
    """CUDA 13 needs driver 580 and covers RTX 50 series. Older drivers use CUDA 12."""
    try:
        return "cu13" if int(str(report.get("driver", "")).split(".")[0]) >= 580 else "cu12"
    except ValueError:
        return "cu12"


def wheel(cuda, tag):
    platform, digest = WHEELS[cuda, tag]
    return f"cuvslam-{VERSION}+{cuda}-{platform}_x86_64.whl", digest


def download(name, digest, folder, cancel, progress):
    path, state = folder / name, hashlib.sha256()
    try:
        with urllib.request.urlopen(RELEASE + name, timeout=45) as response, path.open("xb") as out:
            total, received = int(response.headers.get("Content-Length") or 0), 0
            while block := response.read(1024 * 1024):
                if cancel.is_set():
                    raise InterruptedError()
                out.write(block)
                state.update(block)
                received += len(block)
                progress(0.55 + 0.1 * received / max(total, received), f"Downloading cuVSLAM {received / 2**20:.0f} MiB")
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("Could not download cuVSLAM from GitHub. Check connectivity.") from None
    if state.hexdigest() != digest:
        raise RuntimeError("cuVSLAM checksum mismatch. Nothing was installed.")
    return path


def transfer(folder, distro, root, cancel, progress):
    cmd, data = program(distro, UNPACK, root)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          **_flags()) as proc:
        try:
            proc.stdin.write(data)
            with tarfile.open(fileobj=proc.stdin, mode="w|") as archive:
                for i, path in enumerate(files):
                    if cancel.is_set():
                        raise InterruptedError()
                    if i % 50 == 0 or path.stat().st_size > 2**25:
                        progress(0.7 + 0.2 * i / len(files), f"Copying the cuVSLAM runtime {i + 1}/{len(files)}")
                    entry = archive.gettarinfo(str(path), path.relative_to(folder).as_posix())
                    entry.mode, entry.uid, entry.gid, entry.uname, entry.gname = 0o644, 0, 0, "", ""
                    with path.open("rb") as source:
                        archive.addfile(entry, source)
            proc.stdin.close()
        except BaseException as exc:
            proc.kill()
            if isinstance(exc, OSError) and not isinstance(exc, InterruptedError):
                raise RuntimeError("Copying the cuVSLAM runtime failed. Check free space in Linux.") from None
            raise
        if proc.wait():
            raise RuntimeError("Copying the cuVSLAM runtime failed. Check free space in Linux.")


def install(uv, python, report, cancel, progress):
    from .installer import _run

    progress(0.42, "Checking WSL2" if os.name == "nt" else "Checking Linux runtime")
    distro = find_distro()
    info = probe(distro)
    tag, cuda = python_tag(info), cuda_tag(report)
    name, digest = wheel(cuda, tag)
    version = ".".join(map(str, info["python"]))
    root = f"~/.local/share/feedforward/cuvslam-{VERSION}-{cuda}-py{version}"
    marker().unlink(missing_ok=True)
    marker().parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="cuvslam-", dir=marker().parent) as tmp:
        stage = Path(tmp) / "site"
        target = [str(uv), "pip", "install", "--python", str(python), "--target", str(stage), "--no-config",
                  "--only-binary", ":all:", "--python-version", version, "--python-platform",
                  "x86_64-manylinux_2_39" if tag == "cp312" else "x86_64-manylinux_2_35"]
        _run([*target, "--index-url", "https://pypi.org/simple", "numpy", "pyyaml",
              f"cuda-toolkit[cublas,cusolver,cusparse]=={TOOLKIT[cuda]}"],
             cwd=marker().parent, cancel=cancel, progress=progress, fraction=0.45, stage="Fetching CUDA libraries")
        archive = download(name, digest, Path(tmp), cancel, progress)
        _run([*target, "--no-deps", str(archive)], cwd=marker().parent, cancel=cancel, progress=progress,
             fraction=0.66, stage="Unpacking cuVSLAM")
        (stage / ".complete").write_text(VERSION, encoding="ascii")
        transfer(stage, distro, root, cancel, progress)
    marker().write_text(json.dumps(dict(version=VERSION, distro=distro, root=root, wheel=name)), encoding="utf8")


def launch():
    """Start the tracker. The caller continues on stdin with the JSON header."""
    record = installed()
    if record is None:
        raise RuntimeError("Install cuVSLAM in Setup first.")
    source = (Path(__file__).resolve().parent / "backends/cuvslam_tracker.py").read_text(encoding="utf8")
    # exec() in the loader runs with __name__ set to __main__.
    cmd, data = program(record["distro"], source)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **_flags())
    proc.stdin.write(data)
    return proc, record["root"]
