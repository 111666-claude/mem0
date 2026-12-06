"""Migrate legacy per-user API keys to projects + scopes.

Run inside the mem0 container (the compose API service has PYTHONPATH=/app):

    # Preview what would change (no writes):
    docker compose exec -T mem0 python scripts/migrate_api_keys.py --dry-run

    # Validate + convert all legacy keys and switch the auth pipeline to
    # "compatibility" (old keys keep a bounded degraded grant):
    docker compose exec -T mem0 python scripts/migrate_api_keys.py

    # Convert and require project/scoped keys only:
    docker compose exec -T mem0 python scripts/migrate_api_keys.py --target-mode enforced

    # Roll back to the legacy pipeline immediately (no restart):
    docker compose exec -T mem0 python scripts/migrate_api_keys.py --rollback

The conversion and the mode switch commit in one transaction; an unsafe key
(owner missing, unknown version) is reported as ``degraded`` rather than
guessed.
"""

import argparse
import json
import sys

from db import SessionLocal
from key_migration import MigrationError, rollback_auth_mode, run_migration


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate legacy API keys to projects and scopes.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plan without writing.")
    parser.add_argument(
        "--target-mode",
        choices=["compatibility", "enforced"],
        default="compatibility",
        help="Auth mode to switch to after a successful commit (default: compatibility).",
    )
    parser.add_argument("--rollback", action="store_true", help="Switch the auth pipeline back to legacy mode.")
    args = parser.parse_args()

    with SessionLocal() as db:
        if args.rollback:
            mode = rollback_auth_mode(db)
            print(json.dumps({"mode": mode, "message": "Rolled back to legacy auth behavior."}, indent=2))
            return 0

        try:
            report = run_migration(db, target_mode=args.target_mode, dry_run=args.dry_run)
        except MigrationError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
            return 1

    print(json.dumps(report.to_dict(), indent=2))
    if report.degraded:
        print(
            f"\nWARNING: {report.degraded} key(s) could not be safely converted and are "
            "running under the explicit degraded compatibility grant.",
            file=sys.stderr,
        )
    if args.dry_run:
        print("\nDry run: no changes were committed.", file=sys.stderr)
    else:
        print(f"\nMigration committed; auth pipeline mode is now '{report.mode_after}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
