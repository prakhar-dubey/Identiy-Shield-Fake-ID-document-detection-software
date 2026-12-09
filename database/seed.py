"""Secure database initialization and user seeding from environment or CLI."""

from __future__ import annotations

import argparse
import getpass
import os

from dotenv import load_dotenv

from config.settings import PROJECT_ROOT
from database.connection import get_db_session, init_db
from database.repository import count_users, create_user, get_user_by_username
from utils.logging_config import get_logger

load_dotenv(PROJECT_ROOT / ".env", override=False)
logger = get_logger("database.seed")


def seed_from_env() -> dict[str, bool]:
    """Create initial accounts only when credentials are explicitly supplied in environment."""
    init_db()
    created: dict[str, bool] = {}
    specs = [
        ("ADMIN_USERNAME", "ADMIN_EMAIL", "ADMIN_PASSWORD", "System Administrator", "admin"),
        ("REVIEWER_USERNAME", "REVIEWER_EMAIL", "REVIEWER_PASSWORD", "Document Reviewer", "reviewer"),
        ("DEMO_USER_USERNAME", "DEMO_USER_EMAIL", "DEMO_USER_PASSWORD", "Standard Analyst", "user"),
    ]
    with get_db_session() as session:
        for u_env, e_env, p_env, full_name, role in specs:
            username = os.getenv(u_env, "").strip()
            email = os.getenv(e_env, "").strip()
            password = os.getenv(p_env, "")
            if not username or not email or not password:
                continue
            existing = get_user_by_username(session, username)
            if existing:
                created[username] = False
                continue
            create_user(
                session,
                username=username,
                email=email,
                full_name=full_name,
                plain_password=password,
                role=role,
            )
            created[username] = True
            logger.info("Seeded account '%s' with role '%s'.", username, role)
    return created


def create_user_interactive(username: str, email: str, full_name: str, role: str) -> None:
    """Create an initial user interactively via CLI without storing passwords in source."""
    init_db()
    password = getpass.getpass(f"Enter password for {username} ({role}, min 8 chars): ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        raise ValueError("Passwords do not match.")
    with get_db_session() as session:
        if get_user_by_username(session, username):
            raise ValueError(f"User '{username}' already exists.")
        create_user(
            session,
            username=username,
            email=email,
            full_name=full_name,
            plain_password=password,
            role=role,
        )
    print(f"Created {role} user '{username}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize IdentityShield database and users.")
    parser.add_argument("--from-env", action="store_true", help="Seed accounts from environment variables.")
    parser.add_argument("--create-user", action="store_true", help="Interactively create a user account.")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--email", default="admin@identityshield.local")
    parser.add_argument("--full-name", default="System Administrator")
    parser.add_argument("--role", choices=["admin", "reviewer", "user"], default="admin")
    args = parser.parse_args()

    if args.from_env:
        res = seed_from_env()
        print("Environment seed result:", res)
    elif args.create_user:
        create_user_interactive(args.username, args.email, args.full_name, args.role)
    else:
        init_db()
        with get_db_session() as session:
            total = count_users(session)
        print(f"Database initialized. Current user count: {total}")


if __name__ == "__main__":
    main()
