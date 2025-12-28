#!/usr/bin/env python3
import argparse
import subprocess
import sys
import os
from datetime import datetime
import json
import shutil

def safe_filename(s: str) -> str:
    keep = []
    for c in s:
        if c.isalnum() or c in ('-', '_'):
            keep.append(c)
        else:
            keep.append('_')
    name = ''.join(keep)
    return name[:200]

def main():
    parser = argparse.ArgumentParser(description='Run a command and record outputs to a Markdown file')
    parser.add_argument('--out', '-o', help='Output markdown path (optional)')
    parser.add_argument('cmd', nargs=argparse.REMAINDER, help='Command to run (pass like: python script.py --arg val)')
    args = parser.parse_args()

    if not args.cmd:
        print('Please provide a command to run, e.g.:', file=sys.stderr)
        print('  python tools/run_and_record.py --out runs/example.md -- python -u train_textvqa_textcls.py --help', file=sys.stderr)
        sys.exit(2)

    cmd = args.cmd
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    if args.out:
        out_path = args.out
    else:
        base = 'runs'
        os.makedirs(base, exist_ok=True)
        name = safe_filename(' '.join(cmd))
        out_path = os.path.join(base, f'run_{name}_{timestamp}.md')

    # Run the command
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        exit_code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except FileNotFoundError as e:
        exit_code = -1
        stdout = ''
        stderr = str(e)

    # Try to get git commit
    git_commit = None
    try:
        git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        git_commit = None

    # Python env info
    py_version = sys.version.replace('\n', ' ')
    pip_freeze = None
    try:
        pip_freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    except Exception:
        pip_freeze = None

    # Build markdown
    md_lines = []
    md_lines.append(f'# Run record: {timestamp}')
    md_lines.append('')
    md_lines.append('## Command')
    md_lines.append('')
    md_lines.append('```')
    md_lines.append(' '.join(cmd))
    md_lines.append('```')
    md_lines.append('')
    md_lines.append('## Metadata')
    md_lines.append('')
    md_lines.append(f'- **Timestamp:** {timestamp}')
    md_lines.append(f'- **Exit code:** {exit_code}')
    if git_commit:
        md_lines.append(f'- **Git commit:** {git_commit}')
    md_lines.append(f'- **Python:** {py_version}')
    md_lines.append('')
    md_lines.append('## Stdout')
    md_lines.append('')
    md_lines.append('```')
    md_lines.append(stdout if stdout is not None else '')
    md_lines.append('```')
    md_lines.append('')
    md_lines.append('## Stderr')
    md_lines.append('')
    md_lines.append('```')
    md_lines.append(stderr if stderr is not None else '')
    md_lines.append('```')
    md_lines.append('')
    if pip_freeze:
        md_lines.append('## pip freeze')
        md_lines.append('')
        md_lines.append('```')
        md_lines.append(pip_freeze)
        md_lines.append('```')

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))

    print(f'Wrote run record to: {out_path}')
    sys.exit(exit_code if isinstance(exit_code, int) else 1)

if __name__ == '__main__':
    main()
