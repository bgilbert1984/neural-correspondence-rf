#!/usr/bin/env python3
import os
import sys
import subprocess


def main():
    # Delegate to the validated clean implementation in the same folder.
    script = os.path.join(os.path.dirname(__file__), 'make_ablation_tex_clean.py')
    args = [sys.executable, script] + sys.argv[1:]
    return subprocess.call(args)


if __name__ == '__main__':
    raise SystemExit(main())
