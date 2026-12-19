import os
import re
import subprocess
import sys
import shutil
from pathlib import Path
from datetime import date, datetime
import locale
import regex as re
import importlib.metadata
import importlib.util


from typing import Tuple, Optional, Dict

DATE_RE = re.compile(r"^\s*(\d{8})(?:\.\d+)?\s*$")          # captures YYYYMMDD, allows optional .suffix
RELEASE_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\s*$")         # digit(.digit)+ like 3.2 or 3.2.1.1

def detect_version_format(ver: str) -> str:
    """
    返回 'date' / 'release' / 'invalid'
    """
    if ver is None:
        return "invalid"
    ver = ver.strip()
    if DATE_RE.match(ver):
        return "master"
    if RELEASE_RE.match(ver):
        return "release"
    return "invalid"

def parse_date_version(ver: str) -> Optional[date]:
    """从可能带后缀的 date 版本（例如 '20251011.746' 或 '20251011'）解析出 datetime.date 对象"""
    m = DATE_RE.match(ver)
    if not m:
        return None
    date_part = m.group(1)  # YYYYMMDD
    try:
        dt = datetime.strptime(date_part, "%Y%m%d").date()
        return dt
    except ValueError:
        return None

def parse_release_major_minor(ver: str) -> Optional[Tuple[int, int]]:
    """
    解析 release 版本并返回 (major, minor) 两个整数。
    若无法提取两个数字，则返回 None。
    """
    m = RELEASE_RE.match(ver)
    if not m:
        return None
    parts = m.group(1).split(".")
    if len(parts) < 2:
        return None
    try:
        major = int(parts[0])
        minor = int(parts[1])
        return major, minor
    except ValueError:
        return None

def compare_versions(v1: str, v2: str) -> Dict:
    v1s = v1.strip() if isinstance(v1, str) else ""
    v2s = v2.strip() if isinstance(v2, str) else ""
    fmt1 = detect_version_format(v1s)
    fmt2 = detect_version_format(v2s)

    if fmt1 == "invalid" or fmt2 == "invalid":
        msg = f"Unrecognized HPCC version information,  building env hpcc={v1}, running env hpcc={v2}. \n"
        print("WARNING:", msg)
        return None

    if fmt1 != fmt2:
        msg = f"Hpcc version incompatibility, building env hpcc = {fmt1}, running env hpcc = {fmt2} \n"
        print("WARNING:", msg)
        return None

    # 都是日期格式
    if fmt1 == "master":
        d1 = parse_date_version(v1s)
        d2 = parse_date_version(v2s)
        if d1 is None or d2 is None:
            msg = f"Unrecognized HPCC version information, building env hpcc ='{v1s}', running env hpcc='{v2s}'. \n"
            print("WARNING:", msg)
            return None
        delta_days = abs((d1 - d2).days)
        details = {"v1_date": d1.isoformat(), "v2_date": d2.isoformat(), "delta_days": delta_days}
        if delta_days > 30:
            msg = f"hpcc master version incompatibility, case master hpcc version need less than 30 days (<=30 days) :  building env hpcc: {d1.isoformat()}  running env hpcc=: {d2.isoformat()}(more than {delta_days} days)\n"
            print("WARNING:", msg)
            return None

        else:
            msg = f"hpcc master version matching successful. \n"
            print("INFO:", msg)
            return None

    # 都是 release 格式
    if fmt1 == "release":
        mm1 = parse_release_major_minor(v1s)
        mm2 = parse_release_major_minor(v2s)
        if mm1 is None or mm2 is None:
            msg = f"Unrecognized release major.minor:building env hpcc='{v1s}', building env hpcc='{v2s}'. \n"
            print("WARNING:", msg)
            return None

        details = {"v1_major_minor": mm1, "v2_major_minor": mm2}
        if mm1[0] != mm2[0] or mm1[1] != mm2[1]:
            msg = f"Release hpcc version incompatibility,  building env hpcc={mm1[0]}.{mm1[1]}, building env hpcc={mm2[0]}.{mm2[1]}. \n"
            print("WARNING:", msg)
            return None

        else:
            msg = f"Release major.minor matching,  successful:{mm1[0]}.{mm1[1]}. \n"
            print("INFO:", msg)
            return None

def get_build_hpcc_version(file_path: str) -> str:
    """
    从文件中提取 Build_Hpcc_Version 的值，例如：
    Build_Hpcc_Version = ‘20251011.746, debug, x64’
    → '20251011.746'
    """
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if "Build_Hpcc_Version" in line:
                        # 支持中英文引号，并允许空格
                        match = re.search(r"Build_Hpcc_Version\s*=\s*[\"'‘’“”]?(.*)", line)
                        if match:
                            value = match.group(1).strip()  # 去掉首尾空格
                            # 去掉可能的引号（中英文）
                            value = re.sub(r"[\"'‘’“”]", "", value)
                            # 如果包含逗号，只保留最后一个逗号之前的内容
                            if "." in value:
                                value = value.rsplit(".", 1)[0]
                            # 去掉所有空格
                            value = value.replace(" ", "")
                            return value
        except Exception as e:
            print(f"WARNING get_build_hpcc_version Failed to read version file: {e} \n")
            return None
    else:
        print(f"WARNING get_build_hpcc_version Version file not found at: {file_path} \n")
        return None 
        
    return None

def get_hpcc_version():
    """
    Returns the HPCC SDK Version
    """
    hpcc_path = str(os.getenv('HPCC_PATH','/opt/hpcc'))
    if not os.path.exists(hpcc_path):
        return None
    file_full_path = os.path.join(hpcc_path, 'Version.txt')
    if not os.path.isfile(file_full_path):
        return None

    with open(file_full_path, 'r', encoding='utf-8') as file:
        first_line = file.readline().strip()
    value = first_line.split(":")[-1]
    if "." in value:
        value = value.rsplit(".", 1)[0]
    return value


def parse_hpcc_version_3tup(ver):
    """Parse a HPCC version string into a 3-tuple (major, minor, patch).

    Only the first three dot-separated components are compared; any suffix
    after the third component (e.g. ``38``, ``dev4``, ``custom``, ``dsv4`` in
    ``3.7.0.38.dsv4``) is ignored. Each of the first three components is
    reduced to its leading run of digits so mixed-in letters never break
    parsing. Missing components default to 0.

    Examples:
        ``3.7.0``          -> (3, 7, 0)
        ``3.7.0.38``       -> (3, 7, 0)
        ``3.7.0.38.dev4``  -> (3, 7, 0)
        ``3.7.0.38.custom`` -> (3, 7, 0)
        ``3.7``            -> (3, 7, 0)
        ``3``              -> (3, 0, 0)
    """
    if not ver:
        return (0, 0, 0)
    parts = str(ver).strip().split(".")
    nums = []
    for p in parts[:3]:
        m = re.match(r"\d+", p)
        nums.append(int(m.group(0)) if m else 0)
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def hpcc_version_lt(v1, v2):
    """Return True when v1 is strictly less than v2 (first 3 components)."""
    return parse_hpcc_version_3tup(v1) < parse_hpcc_version_3tup(v2)


def is_hpcc_master_version(ver):
    """Return True if ``ver`` is a master (date-based) HPCC version.

    Master versions use a YYYYMMDD[.build] form such as ``20260531.1200`` and
    are excluded from the release minimum-compatibility comparison. Reuses the
    existing DATE_RE so master/release detection stays consistent with
    :func:`detect_version_format`.
    """
    if not ver:
        return False
    return DATE_RE.match(str(ver)) is not None


def get_min_compatibility_hpcc_version(file_path):
    """
    从 hcoplib/version 文件中读取 Min_Compatibility_Hpcc_Version 的值。
    构建期由 setup.py 写入，运行期读取用于最小兼容版本校验。
    """
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if "Min_Compatibility_Hpcc_Version" in line:
                        match = re.search(r"Min_Compatibility_Hpcc_Version\s*=\s*[\"'‘’“”]?(.*)", line)
                        if match:
                            value = match.group(1).strip()
                            value = re.sub(r"[\"'‘’“”]", "", value)
                            value = value.replace(" ", "")
                            return value if value else None
        except Exception as e:
            print(f"WARNING get_min_compatibility_hpcc_version Failed to read version file: {e} \n")
            return None
    else:
        print(f"WARNING get_min_compatibility_hpcc_version Version file not found at: {file_path} \n")
        return None
    return None


def get_build_torch_version(file_path: str) -> Optional[str]:
    """
    Read Build_Torch_Version from the version file written at build time.
    Returns e.g. '2.10' (major.minor) or None if not found.
    """
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if "Build_Torch_Version" in line:
                        match = re.search(r"Build_Torch_Version\s*=\s*[\"''""“”]?(.*)", line)
                        if match:
                            value = match.group(1).strip()
                            value = re.sub(r"[\"''""“”]", "", value)
                            value = value.replace(" ", "")
                            return value if value else None
        except Exception as e:
            print(f"WARNING get_build_torch_version Failed to read version file: {e}\n")
            return None
    return None


def check_torch_version_compatibility():
    """Check that runtime torch version matches the build-time torch version.

    The native extension modules (.so) are compiled against a specific torch
    version.  Running them with a different torch major.minor will cause
    undefined-symbol errors at import time.  This check catches the mismatch
    early and provides a clear error message.
    """
    import torch as _torch

    dir_path = os.path.dirname(os.path.abspath(__file__))
    version_file = os.path.join(dir_path, "version")
    build_torch_ver = get_build_torch_version(version_file)

    if build_torch_ver is None:
        # Old build without Build_Torch_Version — skip check to avoid false positive.
        print("WARNING Build_Torch_Version not found in version file, skip torch compatibility check.\n")
        return

    runtime_torch_ver = _torch.__version__
    # Compare major.minor only (e.g. "2.10" vs "2.8")
    build_major_minor = ".".join(build_torch_ver.split(".")[:2])
    runtime_major_minor = ".".join(runtime_torch_ver.split(".")[:2])

    if build_major_minor != runtime_major_minor:
        sys.stderr.write(
            "WARNING: Torch version mismatch. "
            f"hcoplib was built with torch {build_torch_ver} "
            f"but the current environment has torch {runtime_torch_ver}. "
            f"Please install hcoplib built with torch {runtime_major_minor}.\n"
        )
        return

    print(
        f"INFO: Torch version compatibility check passed: "
        f"build={build_torch_ver}, runtime={runtime_torch_ver}.\n"
    )

def _hpcc_min_compatibility_ok(*, verbose: bool = True) -> bool:
    """HPCC 最小兼容版本校验：通过返回 True，不通过返回 False（不再 sys.exit）。"""
    run_hpcc_version = get_hpcc_version()

    if is_hpcc_master_version(run_hpcc_version):
        if verbose:
            print(f"INFO: HPCC version {run_hpcc_version} is a master (date-based) "
                  f"build; skip minimum compatibility check.\n")
        return True

    dir_path = os.path.dirname(os.path.abspath(__file__))
    version_file = os.path.join(dir_path, "version")
    min_compat_version = get_min_compatibility_hpcc_version(version_file)

    if min_compat_version is None:
        print("WARNING Min_Compatibility_Hpcc_Version not found in version file, "
              "skip minimum compatibility check.\n")
        return True

    if run_hpcc_version is None:
        sys.stderr.write(
            "ERROR: Cannot detect running HPCC version; minimum required is "
            f"{min_compat_version}.\n")
        return False

    if hpcc_version_lt(run_hpcc_version, min_compat_version):
        sys.stderr.write(
            f"ERROR: Running HPCC version {run_hpcc_version} is lower than the "
            f"minimum required {min_compat_version} (compared by major.minor.patch).\n")
        return False

    if verbose:
        print(f"INFO: HPCC minimum compatibility check passed: "
              f"{run_hpcc_version} >= {min_compat_version}.\n")
    return True


# 向后兼容：保留旧名，但语义改为「不通过则抛异常」而非 sys.exit。
def check_hpcc_min_compatibility() -> None:
    if not _hpcc_min_compatibility_ok():
        raise RuntimeError(
            "HPCC minimum compatibility check failed (see error above).")

def hcoplib_version_check():
    run_hpcc_version = get_hpcc_version()
    dir_path = os.path.dirname(os.path.abspath(__file__))
    version_file = dir_path + '/' + "version"
    build_hpcc_version = get_build_hpcc_version(version_file)
    if run_hpcc_version is not None and build_hpcc_version is not None:
        compare_versions(build_hpcc_version, run_hpcc_version)
    else:
        print("WARNING Get hpcc version or get hcoplib build hpcc version Fail.\n")

def get_version() -> str:
    # 供 pyproject.toml 的 dynamic version 使用，必须返回字符串。
    version_path = os.path.join(os.path.dirname(__file__), "version")
    version = "unknown"
    if os.path.exists(version_path):
        try:
            with open(version_path, "r", encoding="utf-8") as f:  
                version = f.read().strip()
        except Exception as e:
            print(f"WARNING Failed to read version file: {e} \n")
    else:
        print(f"WARNING Version file not found at: {version_path} \n")

    print(f"Version info:{version} \n")

def check_env(*, strict: bool = True, verbose: bool = True) -> bool:
    """显式环境自检：torch / HPCC 版本兼容性。

    以前这些检查在 import 时自动运行且会 sys.exit(1)，导致「仅仅 import
    hcoplib 就可能杀死解释器」。现在改为显式调用：

        import hcoplib
        hcoplib.check_env()            # 不兼容时抛 RuntimeError
        hcoplib.check_env(strict=False)  # 只告警，永不退出/抛异常

    Args:
        strict: True 时 HPCC 低于最小兼容版本抛 RuntimeError；
                False 时仅告警并返回 False。
        verbose: 是否打印 INFO banner。
    Returns:
        bool: 环境是否通过 HPCC 最小兼容性检查。
    """
    if verbose:
        print(f"INFO hcoplib version: {get_version()}\n")

    # torch 兼容性：本就只告警，保持不变。
    check_torch_version_compatibility()

    # HPCC master/release 版本一致性：只告警。
    hcoplib_version_check()

    # HPCC 最小兼容版本：check_hpcc_min_compatibility 不通过时抛 RuntimeError。
    try:
        check_hpcc_min_compatibility()
        return True
    except RuntimeError:
        if strict:
            raise
        return False
if os.environ.get("HCOPLIB_AUTO_CHECK", "1") == "1":    
    check_env(strict=True)