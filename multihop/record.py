"""Run records: atomic JSON files, a fresh output directory, and a snapshot of the source that ran."""
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

# Directories that are never source, so a snapshot does not copy earlier runs' snapshots.
NOT_SOURCE = frozenset({'runs', '__pycache__'})


def write_json(path, value):
    """Write JSON atomically, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def create(output, *packages):
    """Make a new output directory, refusing one inside a package's source (its runs/ is fine)."""
    output = Path(output).resolve()
    for package in map(lambda p: Path(p).resolve(), packages):
        if output == package or (package in output.parents and not NOT_SOURCE & set(output.relative_to(package).parts)):
            raise ValueError(f'output must be outside {package.name}/ or under its runs/')
    output.mkdir(parents=True, exist_ok=False)
    return output


def save_source(output, *packages):
    """Copy the packages' Python files into output/source, so a run records the code that ran."""
    source = Path(output) / 'source'
    for package in map(lambda p: Path(p).resolve(), packages):
        for path in sorted(package.rglob('*.py')):
            relative = path.relative_to(package)
            if not NOT_SOURCE & set(relative.parts):
                target = source / package.name / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    return source


def environment(packages=()):
    """Interpreter and package versions."""
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(python=sys.version, executable=sys.executable, platform=sys.platform, packages=versions)
