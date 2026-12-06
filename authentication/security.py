"""Argon2id password hashing, password validation, and role-based permissions."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
)

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "super_admin": {
        "view_dashboard",
        "run_recognition",
        "register_student",
        "edit_student",
        "delete_student",
        "delete_biometrics",
        "train_model",
        "manage_attendance",
        "manual_override",
        "export_reports",
        "manage_settings",
        "manage_admins",
        "manage_backups",
        "view_audit_logs",
    },
    "admin": {
        "view_dashboard",
        "run_recognition",
        "register_student",
        "edit_student",
        "delete_student",
        "delete_biometrics",
        "train_model",
        "manage_attendance",
        "manual_override",
        "export_reports",
        "manage_settings",
        "manage_backups",
        "view_audit_logs",
    },
    "operator": {
        "view_dashboard",
        "run_recognition",
        "manage_attendance",
        "export_reports",
    },
    "viewer": {
        "view_dashboard",
        "export_reports",
    },
}


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using Argon2id."""
    if not plain_password:
        raise ValueError("Password cannot be empty.")
    return _HASHER.hash(plain_password)


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a plain-text password against an Argon2id hash."""
    if not plain_password or not stored_hash:
        return False
    try:
        return _HASHER.verify(stored_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def needs_rehash(stored_hash: str) -> bool:
    """Return True if the Argon2 hash parameters should be upgraded."""
    try:
        return _HASHER.check_needs_rehash(stored_hash)
    except InvalidHashError:
        return False


def validate_password_strength(password: str) -> tuple[bool, str]:
    """Validate minimum password complexity rules."""
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not any(c.isupper() for c in password):
        return False, "Password must contain at least one uppercase letter."
    if not any(c.islower() for c in password):
        return False, "Password must contain at least one lowercase letter."
    if not any(c.isdigit() for c in password):
        return False, "Password must contain at least one digit."
    return True, "OK"


def has_permission(role: str, permission: str) -> bool:
    """Check whether a role is granted the given permission."""
    return permission in ROLE_PERMISSIONS.get(role, set())
