"""
core/security.py
================
JWT token creation + verification.
Password hashing with bcrypt directly (NOT passlib).

WHY NOT passlib:
  passlib has not been updated since 2020 and its bcrypt wrapper runs an
  internal self-test that crashes on Python 3.13 with:
    ValueError: password cannot be longer than 72 bytes
  We use the 'bcrypt' package directly instead — same algorithm, no bugs.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.postgres import get_db


# ===========================================================================
# Password hashing — bcrypt direct (Python 3.13 compatible)
# ===========================================================================

def hash_password(plain: str) -> str:
    """Hash a plain-text password. Returns a bcrypt hash string."""
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(plain.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plain-text password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


# ===========================================================================
# JWT
# ===========================================================================

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def create_access_token(subject: str, expires_delta: Optional[timedelta] = None) -> str:
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {"sub": subject, "exp": expire}
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


# ===========================================================================
# FastAPI dependency — resolves the current authenticated user from JWT
# ===========================================================================

async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
):
    """
    Decodes the Bearer JWT and returns the User ORM object.
    Raises HTTP 401 if the token is missing, invalid, or expired.
    """
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM]
        )
        user_id: str = payload.get("sub")
        if user_id is None:
            raise credentials_exc
    except JWTError:
        raise credentials_exc

    from app.db.postgres import get_user_by_id
    user = await get_user_by_id(db, user_id)
    if user is None:
        raise credentials_exc
    return user