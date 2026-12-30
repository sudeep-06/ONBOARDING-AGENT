#!/usr/bin/env bash
set -euo pipefail

# Automated timestamped backup for RepoMind data (SQLite + FAISS + artifacts).
DATA_DIR="${REPOMIND_DATA_DIR:-./data}"
BACKUP_DIR="${REPOMIND_BACKUP_DIR:-./backups}"
RETENTION_DAYS="${REPOMIND_BACKUP_RETENTION_DAYS:-14}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ARCHIVE="${BACKUP_DIR}/repomind-backup-${TIMESTAMP}.tar.gz"

mkdir -p "${BACKUP_DIR}"

if [[ ! -d "${DATA_DIR}" ]]; then
  echo "Data directory not found: ${DATA_DIR}" >&2
  exit 1
fi

tar -czf "${ARCHIVE}" -C "$(dirname "${DATA_DIR}")" "$(basename "${DATA_DIR}")"
echo "Backup created: ${ARCHIVE}"

if [[ -n "${POSTGRES_DSN:-}" ]] && command -v pg_dump >/dev/null 2>&1; then
  PG_DUMP_FILE="${BACKUP_DIR}/repomind-postgres-${TIMESTAMP}.sql.gz"
  pg_dump "${POSTGRES_DSN}" | gzip > "${PG_DUMP_FILE}"
  echo "Postgres backup created: ${PG_DUMP_FILE}"
fi

# Prune backups older than retention window
find "${BACKUP_DIR}" -type f -name "repomind-*.gz" -mtime +"${RETENTION_DAYS}" -delete
