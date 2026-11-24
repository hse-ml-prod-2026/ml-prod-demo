#!/usr/bin/env bash
# Linux/WSL2 x86_64; сеть для PyPI и базы уязвимостей. Не публикует тег.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Нужен Linux/WSL2 x86_64' >&2; exit 1; }
[[ "$(uv --version | awk '{print $2}')" == 0.13.9 ]] || { echo 'Нужен uv 0.13.9 (см. README)' >&2; exit 1; }
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --upgrade ) ]]; then echo 'Использование: bash scripts/refresh-dependencies.sh [--upgrade]' >&2; exit 1; fi
# Не оставлять старое подтверждение после неуспешной повторной проверки.
rm -f artifacts/dependency-audit/manifest.json artifacts/s01-release/release.json
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
uv python install 3.13
# Первый запуск создаёт lock; явный --upgrade обновляет ранее разрешённые версии.
uv lock "$@"
uv sync --locked --no-build
uv pip check --python .venv/bin/python
# Экспорт — только временный вход независимого аудитора; источник истины — uv.lock.
uv export --locked --no-dev --no-emit-project --format requirements.txt --no-header --no-annotate -o "$stage/runtime.txt"
uv export --locked --no-emit-project --format requirements.txt --no-header --no-annotate -o "$stage/dev.txt"
# Аудитор запускается отдельно от окружения ML; проверяется текущая платформа Linux.
uvx --python 3.13 --from pip-audit==2.10.1 pip-audit -r "$stage/runtime.txt" --require-hashes --disable-pip --strict --format json > "$stage/audit-runtime.json"
uvx --python 3.13 --from pip-audit==2.10.1 pip-audit -r "$stage/dev.txt" --require-hashes --disable-pip --strict --format json > "$stage/audit-dev.json"
uv run --locked python -m data.generate
uv run --locked python -m training.train
uv run --locked python -m pytest -q
mkdir -p artifacts/dependency-audit
cp "$stage/"{runtime.txt,dev.txt,audit-runtime.json,audit-dev.json} artifacts/dependency-audit/
uv run --locked python - <<'PY'
import hashlib, json, platform, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
paths = [Path(name) for name in ('pyproject.toml', 'uv.lock', '.python-version', 'artifacts/dependency-audit/runtime.txt', 'artifacts/dependency-audit/dev.txt', 'artifacts/dependency-audit/audit-runtime.json', 'artifacts/dependency-audit/audit-dev.json')]
for name in ('audit-runtime.json', 'audit-dev.json'):
    report = json.loads((Path('artifacts/dependency-audit') / name).read_text())
    deps = report['dependencies']
    if not deps or any(d.get('vulns') or d.get('skip_reason') for d in deps):
        raise SystemExit(f'Неполный или неуспешный аудит: {name}')
record = {'audited_at': datetime.now(timezone.utc).isoformat(), 'platform': platform.platform(), 'python': sys.version.split()[0], 'uv': subprocess.check_output(['uv','--version'], text=True).strip(), 'auditor': 'pip-audit==2.10.1', 'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
Path('artifacts/dependency-audit/manifest.json').write_text(json.dumps(record, indent=2)+'\n')
PY
printf '\nГотово: uv.lock, аудит, обучение и тесты. Проверьте Git-дифф и зафиксируйте исходники и uv.lock. Затем: uv run --locked python scripts/verify-s01.py\n'
