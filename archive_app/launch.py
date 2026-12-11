"""Launch the guarded ARChive server with one embedding model and library."""

import argparse
import os
import sys
from pathlib import Path

from archive_app.embedding_profiles import DEFAULT_PROFILE_NAME, PROFILES


def main():
    budgets = ", ".join(f"{name} {p.memory_mib} MiB" for name, p in PROFILES.items())
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"Default worker budgets: {budgets}.")
    parser.add_argument("--embedding-model", choices=PROFILES,
                        help=f"Embedding profile and library (default: {DEFAULT_PROFILE_NAME})")
    parser.add_argument("--embedding-memory-mib", type=int, help="Override this worker's memory budget")
    parser.add_argument("--archive", help="Base archive path (each profile uses a sibling directory)")
    args = parser.parse_args()
    if args.embedding_memory_mib is not None and args.embedding_memory_mib <= 0:
        parser.error("--embedding-memory-mib must be positive")
    for key, value in (("ARCHIVE_EMBEDDING_MODEL", args.embedding_model),
                       ("ARCHIVE_EMBEDDING_MEMORY_MIB", args.embedding_memory_mib),
                       ("ARCHIVE_DB", args.archive)):
        if value is not None:
            os.environ[key] = str(value)
    server = Path(__file__).resolve().parents[1] / "web_app.py"
    os.execv(sys.executable, [sys.executable, "-m", "archive_app.memory_guard",
                              sys.executable, str(server)])


if __name__ == "__main__":
    main()
