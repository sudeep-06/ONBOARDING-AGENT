#!/usr/bin/env bash
set -euo pipefail

# Restore a RepoMind backup archive created by scripts/backup.sh.
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <backup-archive.tar.gz> [target-parent-dir]" >&2
  exit 1
fi

ARCHIVE="$1"
TARGET_PARENT="${2:-.}"

if [[ ! -f "${ARCHIVE}" ]]; then
  echo "Backup archive not found: ${ARCHIVE}" >&2
  exit 1
fi

mkdir -p "${TARGET_PARENT}"
tar -xzf "${ARCHIVE}" -C "${TARGET_PARENT}"
echo "Restored ${ARCHIVE} into ${TARGET_PARENT}"
