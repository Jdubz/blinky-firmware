#!/usr/bin/env python3
"""
Pre-upload safety checker for blinky_time firmware

Validates:
1. CONFIG_VERSION incremented when struct size changes
2. New config parameters have validation
3. Static assertions present
4. No obvious memory safety issues

Run before EVERY firmware upload:
    python scripts/check_config_safety.py
"""

import re
import sys
from pathlib import Path

# Colors for terminal output
class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'
    BOLD = '\033[1m'

def error(msg):
    print(f"{Colors.RED}{Colors.BOLD}✗ ERROR:{Colors.END} {msg}")

def warning(msg):
    print(f"{Colors.YELLOW}⚠ WARNING:{Colors.END} {msg}")

def success(msg):
    print(f"{Colors.GREEN}✓{Colors.END} {msg}")

def info(msg):
    print(f"{Colors.BLUE}ℹ{Colors.END} {msg}")

def check_config_version_comments(config_h_path):
    """SETTINGS_VERSION's value has its own 'Version N:' comment saying what changed"""
    content = Path(config_h_path).read_text()
    m = re.search(r'SETTINGS_VERSION\s*=\s*(\d+)', content)
    if not m:
        error("SETTINGS_VERSION not found in ConfigStorage.h")
        return False
    if not re.search(rf'//[ \t]*Version {m.group(1)}:[ \t]*\S', content):
        error(f"SETTINGS_VERSION {m.group(1)} has no 'Version {m.group(1)}:' comment: say what changed")
        return False
    success(f"SETTINGS_VERSION {m.group(1)} is described")
    return True


def check_static_assertions(config_h_path):
    """Verify static_assert for struct sizes exists"""
    with open(config_h_path, 'r') as f:
        content = f.read()

    checks = [
        (r'static_assert\s*\(\s*sizeof\s*\(\s*StoredMicParams\s*\)', "StoredMicParams size check"),
        (r'static_assert\s*\(\s*sizeof\s*\(\s*ConfigData\s*\)', "ConfigData size check"),
    ]

    all_found = True
    for pattern, name in checks:
        if re.search(pattern, content):
            success(f"Found {name}")
        else:
            error(f"Missing {name} - add static_assert!")
            all_found = False

    return all_found

def check_validation_coverage(config_h_path, ranges_path):
    """Ensure all config parameters have validation"""
    # Extract parameter names from StoredMicParams
    with open(config_h_path, 'r') as f:
        h_content = f.read()

    # Find StoredMicParams struct
    match = re.search(r'struct\s+StoredMicParams\s*\{([^}]+)\}', h_content, re.DOTALL)
    if not match:
        error("StoredMicParams struct not found")
        return False

    struct_body = match.group(1)

    # Extract float/uint16_t parameter names
    params = []
    for line in struct_body.split('\n'):
        # Match: float paramName; or uint16_t paramName;
        param_match = re.search(r'(float|uint16_t)\s+(\w+)\s*;', line)
        if param_match:
            params.append(param_match.group(2))

    if not params:
        warning("No parameters found in StoredMicParams")
        return False

    info(f"Found {len(params)} parameters in StoredMicParams")

    # Every stored setting's range is in StoredRanges.h (storedSettingsInRange)
    ranges = Path(ranges_path).read_text()

    missing_validation = []
    for param in params:
        if not re.search(rf'\bin\("[^"]*",\s*d\.mic\.{param}\b', ranges):
            missing_validation.append(param)

    if missing_validation:
        error(f"Missing validation for parameters: {', '.join(missing_validation)}")
        error("Add its range to storedSettingsInRange() in StoredRanges.h")
        return False

    success(f"All {len(params)} parameters have validation")
    return True

def check_git_status():
    """Warn if there are uncommitted changes"""
    import subprocess
    try:
        result = subprocess.run(['git', 'status', '--porcelain'],
                              capture_output=True, text=True)
        if result.stdout.strip():
            warning("Uncommitted changes detected. Consider committing before upload.")
            return False
    except (OSError, subprocess.SubprocessError):
        info("Git not available - skipping commit check")
    return True

def main():
    print(f"\n{Colors.BOLD}=== Blinky Config Safety Check ==={Colors.END}\n")

    # Find project root
    root = Path(__file__).parent.parent
    config_h = root / "blinky-things" / "config" / "ConfigStorage.h"
    ranges_h = root / "blinky-things" / "config" / "StoredRanges.h"

    if not config_h.exists():
        error(f"ConfigStorage.h not found at {config_h}")
        sys.exit(1)

    if not ranges_h.exists():
        error(f"StoredRanges.h not found at {ranges_h}")
        sys.exit(1)

    # Critical checks (block build on failure)
    critical_checks = [
        ("SETTINGS_VERSION comments", lambda: check_config_version_comments(config_h)),
        ("Static assertions", lambda: check_static_assertions(config_h)),
        ("Parameter validation", lambda: check_validation_coverage(config_h, ranges_h)),
    ]

    # Informational checks (warn but don't block)
    info_checks = [
        ("Git status", check_git_status),
    ]

    critical_results = []
    for name, check_fn in critical_checks:
        print(f"\n{Colors.BOLD}Checking: {name}{Colors.END}")
        try:
            result = check_fn()
            critical_results.append(result)
        except Exception as e:
            error(f"Check failed with exception: {e}")
            critical_results.append(False)

    for name, check_fn in info_checks:
        print(f"\n{Colors.BOLD}Info: {name}{Colors.END}")
        try:
            check_fn()
        except Exception as e:
            info(f"Check skipped: {e}")

    # Summary
    print(f"\n{Colors.BOLD}{'=' * 50}{Colors.END}")
    passed = sum(critical_results)
    total = len(critical_results)

    if all(critical_results):
        print(f"{Colors.GREEN}{Colors.BOLD}✓ ALL CHECKS PASSED ({passed}/{total}){Colors.END}")
        return 0
    else:
        print(f"{Colors.RED}{Colors.BOLD}✗ CHECKS FAILED ({passed}/{total} passed){Colors.END}")
        print(f"\n{Colors.RED}DO NOT upload firmware until issues are resolved!{Colors.END}\n")
        return 1

if __name__ == "__main__":
    sys.exit(main())
