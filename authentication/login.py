"""Administrator authentication, RBAC management, and audit integration."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from authentication.security import (
    ROLE_PERMISSIONS,
    has_permission,
    hash_password,
    needs_rehash,
    validate_password_strength,
    verify_password,
)
from database.database import DatabaseManager


class AuthService:
    """Handles admin login, logout, password changes, user creation, and RBAC."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def authenticate(self, username: str, password: str) -> Optional[dict[str, Any]]:
        """Authenticate an administrator and record login timestamp + audit event."""
        clean_user = username.strip()
        if not clean_user or not password:
            return None

        admin = self.db.fetchone(
            """
            SELECT admin_id, username, full_name, password_hash, role, is_active, created_at, last_login_at
            FROM admins
            WHERE username = ?
            """,
            (clean_user,),
        )
        if admin is None or not admin["is_active"]:
            self.db.log_audit(
                username=clean_user or "unknown",
                action="LOGIN_FAILED",
                target_type="admin",
                details="Invalid username, inactive account, or missing credentials.",
            )
            return None

        if not verify_password(password, admin["password_hash"]):
            self.db.log_audit(
                username=clean_user,
                action="LOGIN_FAILED",
                target_type="admin",
                target_id=str(admin["admin_id"]),
                details="Incorrect password.",
                admin_id=admin["admin_id"],
            )
            return None

        now = datetime.now().isoformat(timespec="seconds")
        with self.db.transaction() as conn:
            if needs_rehash(admin["password_hash"]):
                conn.execute(
                    "UPDATE admins SET password_hash = ?, last_login_at = ? WHERE admin_id = ?",
                    (hash_password(password), now, admin["admin_id"]),
                )
            else:
                conn.execute(
                    "UPDATE admins SET last_login_at = ? WHERE admin_id = ?",
                    (now, admin["admin_id"]),
                )

        self.db.log_audit(
            username=admin["username"],
            action="LOGIN_SUCCESS",
            target_type="admin",
            target_id=str(admin["admin_id"]),
            details=f"Logged in with role '{admin['role']}'.",
            admin_id=admin["admin_id"],
        )

        admin.pop("password_hash", None)
        admin["last_login_at"] = now
        return admin

    def logout(self, admin_user: Optional[dict[str, Any]]) -> None:
        """Record logout event in the audit log."""
        if not admin_user:
            return
        self.db.log_audit(
            username=admin_user["username"],
            action="LOGOUT",
            target_type="admin",
            target_id=str(admin_user["admin_id"]),
            details="Administrator logged out.",
            admin_id=admin_user["admin_id"],
        )

    def change_password(
        self,
        admin_id: int,
        current_password: str,
        new_password: str,
    ) -> tuple[bool, str]:
        """Change password after verifying the current password and strength rules."""
        admin = self.db.fetchone(
            "SELECT admin_id, username, password_hash FROM admins WHERE admin_id = ?",
            (admin_id,),
        )
        if admin is None:
            return False, "Administrator account not found."

        if not verify_password(current_password, admin["password_hash"]):
            return False, "Current password is incorrect."

        ok, msg = validate_password_strength(new_password)
        if not ok:
            return False, msg

        new_hash = hash_password(new_password)
        self.db.execute(
            "UPDATE admins SET password_hash = ? WHERE admin_id = ?",
            (new_hash, admin_id),
        )
        self.db.log_audit(
            username=admin["username"],
            action="CHANGE_PASSWORD",
            target_type="admin",
            target_id=str(admin_id),
            details="Password updated by account owner.",
            admin_id=admin_id,
        )
        return True, "Password updated successfully."

    def create_admin(
        self,
        actor: dict[str, Any],
        username: str,
        full_name: str,
        password: str,
        role: str,
    ) -> tuple[bool, str]:
        """Create a new admin account (requires manage_admins permission)."""
        if not has_permission(actor.get("role", ""), "manage_admins"):
            return False, "Permission denied: only super_admin can create accounts."

        clean_user = username.strip()
        clean_name = full_name.strip()
        if not clean_user or not clean_name:
            return False, "Username and full name are required."
        if role not in ROLE_PERMISSIONS:
            return False, f"Invalid role: {role}"

        ok, msg = validate_password_strength(password)
        if not ok:
            return False, msg

        existing = self.db.fetchone("SELECT 1 FROM admins WHERE username = ?", (clean_user,))
        if existing is not None:
            return False, f"Username '{clean_user}' already exists."

        now = datetime.now().isoformat(timespec="seconds")
        new_id = self.db.execute(
            """
            INSERT INTO admins (username, full_name, password_hash, role, is_active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            """,
            (clean_user, clean_name, hash_password(password), role, now),
        )
        self.db.log_audit(
            username=actor["username"],
            action="CREATE_ADMIN",
            target_type="admin",
            target_id=str(new_id),
            details=f"Created user '{clean_user}' with role '{role}'.",
            admin_id=actor["admin_id"],
        )
        return True, f"Administrator '{clean_user}' created."

    def set_admin_active(
        self,
        actor: dict[str, Any],
        target_admin_id: int,
        is_active: bool,
    ) -> tuple[bool, str]:
        """Enable or disable an admin account (cannot disable self)."""
        if not has_permission(actor.get("role", ""), "manage_admins"):
            return False, "Permission denied."
        if actor["admin_id"] == target_admin_id and not is_active:
            return False, "You cannot deactivate your own active session account."

        target = self.db.fetchone("SELECT username FROM admins WHERE admin_id = ?", (target_admin_id,))
        if target is None:
            return False, "Target account not found."

        self.db.execute(
            "UPDATE admins SET is_active = ? WHERE admin_id = ?",
            (1 if is_active else 0, target_admin_id),
        )
        self.db.log_audit(
            username=actor["username"],
            action="UPDATE_ADMIN_STATUS",
            target_type="admin",
            target_id=str(target_admin_id),
            details=f"Set '{target['username']}' active={is_active}.",
            admin_id=actor["admin_id"],
        )
        return True, "Account status updated."

    def list_admins(self) -> list[dict[str, Any]]:
        """Return all administrator accounts without password hashes."""
        return self.db.fetchall(
            """
            SELECT admin_id, username, full_name, role, is_active, created_at, last_login_at
            FROM admins
            ORDER BY admin_id ASC
            """
        )

    def get_audit_logs(self, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch recent audit log entries."""
        return self.db.fetchall(
            """
            SELECT audit_id, timestamp, username, action, target_type, target_id, details
            FROM audit_logs
            ORDER BY audit_id DESC
            LIMIT ?
            """,
            (limit,),
        )
