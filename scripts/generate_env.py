"""Generate a local .env file from .env.example with cryptographically strong secrets."""
from __future__ import annotations

import argparse
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parent.parent


def generate_env_content(template: str) -> str:
    replacements = {
        "JWT_SECRET": secrets.token_urlsafe(48),
        "POSTGRES_PASSWORD": secrets.token_urlsafe(24),
        "NEO4J_PASSWORD": secrets.token_urlsafe(24),
    }
    out_lines: list[str] = []
    for line in template.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, val = line.split("=", 1)
            k = key.strip()
            if k in replacements and not val.strip():
                out_lines.append(f"{k}={replacements[k]}")
                continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate .env with random secrets.")
    parser.add_argument("--example", default=str(ROOT / ".env.example"))
    parser.add_argument("--output", default=str(ROOT / ".env"))
    parser.add_argument("--force", action="store_true", help="Overwrite existing .env")
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists() and not args.force:
        print(f"{out_path} already exists. Pass --force to overwrite.")
        return 1

    template = Path(args.example).read_text(encoding="utf-8")
    out_path.write_text(generate_env_content(template), encoding="utf-8")
    print(f"Generated {out_path} with fresh secrets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
