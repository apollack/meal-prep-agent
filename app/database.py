# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Firestore persistence helpers using Application Default Credentials (ADC).

Provides read/write access to ``pantry``, ``user_profiles``, ``meal_plans``,
and ``user_analytics`` collections with bounded timeouts and graceful fallback
signaling when credentials are unavailable or Firestore is unreachable.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from google.api_core import exceptions as gcp_exceptions
from google.auth import exceptions as auth_exceptions
from google.cloud import firestore

logger = logging.getLogger(__name__)

PANTRY_COLLECTION = "pantry"
USER_PROFILES_COLLECTION = "user_profiles"
MEAL_PLANS_COLLECTION = "meal_plans"
USER_ANALYTICS_COLLECTION = "user_analytics"

DEFAULT_FIRESTORE_TIMEOUT = float(os.environ.get("FIRESTORE_TIMEOUT_SECONDS", "5.0"))
_PLACEHOLDER_PROJECTS = frozenset({"", "your-gcp-project-id"})


def _resolve_project_id(explicit_project: str | None = None) -> str | None:
    """Resolve a non-placeholder GCP project ID from arguments or environment."""
    candidate = (
        explicit_project
        if explicit_project is not None
        else os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    ).strip()
    if candidate in _PLACEHOLDER_PROJECTS:
        return None
    return candidate


def get_firestore_client(
    project: str | None = None,
    database: str | None = None,
) -> firestore.Client | None:
    """Initialize a Firestore client using Application Default Credentials.

    Args:
        project: Optional GCP project ID override. Defaults to
            ``GOOGLE_CLOUD_PROJECT`` or ADC project discovery.
        database: Optional Firestore database ID. Defaults to
            ``FIRESTORE_DATABASE`` env var or ``(default)``.

    Returns:
        A configured :class:`google.cloud.firestore.Client` instance, or ``None``
        if Application Default Credentials are missing or initialization fails.
    """
    if os.environ.get("DISABLE_FIRESTORE", "").strip().lower() in {"1", "true", "yes"}:
        return None

    resolved_project = _resolve_project_id(project)
    resolved_db = (database or os.environ.get("FIRESTORE_DATABASE", "")).strip() or None

    client_kwargs: dict[str, Any] = {}
    if resolved_project is not None:
        client_kwargs["project"] = resolved_project
    if resolved_db is not None:
        client_kwargs["database"] = resolved_db

    try:
        return firestore.Client(**client_kwargs)
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore client unavailable via ADC; falling back to local files: %s",
            exc,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Unexpected error creating Firestore client; using local fallback: %s",
            exc,
        )
        return None


def fetch_pantry_from_firestore(
    user_id: str,
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> list[dict[str, Any]] | None:
    """Fetch pantry inventory items for ``user_id`` from the ``pantry`` collection.

    Args:
        user_id: Household/user key in the ``pantry`` collection.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        List of raw pantry item dicts when the document exists in Firestore,
        or ``None`` if the document is absent, timed out, or unreachable.
    """
    clean_id = user_id.strip()
    if not clean_id:
        return None

    client = get_firestore_client()
    if client is None:
        return None

    try:
        doc_ref = client.collection(PANTRY_COLLECTION).document(clean_id)
        snapshot = doc_ref.get(timeout=timeout)
        if not snapshot.exists:
            return None
        payload = snapshot.to_dict() or {}
        items = payload.get("items")
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
        return None
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore read failed for pantry/%s; falling back to local JSON: %s",
            clean_id,
            exc,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Unexpected error reading pantry/%s from Firestore: %s",
            clean_id,
            exc,
        )
        return None


def save_pantry_to_firestore(
    user_id: str,
    items: list[dict[str, Any]],
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> bool:
    """Persist pantry items for ``user_id`` into the ``pantry`` collection.

    Args:
        user_id: Household/user key in the ``pantry`` collection.
        items: Serialized pantry item dictionaries.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        ``True`` when persisted to Firestore, ``False`` otherwise.
    """
    clean_id = user_id.strip()
    if not clean_id:
        return False

    client = get_firestore_client()
    if client is None:
        return False

    payload = {
        "user_id": clean_id,
        "items": items,
        "updated_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    try:
        doc_ref = client.collection(PANTRY_COLLECTION).document(clean_id)
        doc_ref.set(payload, merge=True, timeout=timeout)
        return True
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning("Firestore write failed for pantry/%s: %s", clean_id, exc)
        return False
    except Exception as exc:
        logger.warning(
            "Unexpected error writing pantry/%s to Firestore: %s", clean_id, exc
        )
        return False


def fetch_user_profile_from_firestore(
    user_id: str,
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> dict[str, Any] | None:
    """Fetch a user profile document from ``user_profiles`` keyed by ``user_id``.

    Args:
        user_id: User identifier serving as the Firestore document ID.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        Profile dictionary if found in Firestore, else ``None``.
    """
    clean_id = user_id.strip()
    if not clean_id:
        return None

    client = get_firestore_client()
    if client is None:
        return None

    try:
        doc_ref = client.collection(USER_PROFILES_COLLECTION).document(clean_id)
        snapshot = doc_ref.get(timeout=timeout)
        if not snapshot.exists:
            return None
        data = snapshot.to_dict()
        return data if isinstance(data, dict) else None
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore read failed for user_profiles/%s; falling back to local JSON: %s",
            clean_id,
            exc,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Unexpected error reading user_profiles/%s from Firestore: %s",
            clean_id,
            exc,
        )
        return None


def save_user_profile_to_firestore(
    user_id: str,
    profile_data: dict[str, Any],
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> bool:
    """Write or merge a user profile into ``user_profiles`` keyed by ``user_id``.

    Args:
        user_id: User identifier serving as the Firestore document ID.
        profile_data: Validated ``UserProfile`` dictionary.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        ``True`` if written to Firestore successfully, ``False`` on fallback.
    """
    clean_id = user_id.strip()
    if not clean_id:
        return False

    client = get_firestore_client()
    if client is None:
        return False

    payload = {
        **profile_data,
        "user_id": clean_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    try:
        doc_ref = client.collection(USER_PROFILES_COLLECTION).document(clean_id)
        doc_ref.set(payload, merge=True, timeout=timeout)
        return True
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore write failed for user_profiles/%s; falling back to local JSON: %s",
            clean_id,
            exc,
        )
        return False
    except Exception as exc:
        logger.warning(
            "Unexpected error writing user_profiles/%s to Firestore: %s",
            clean_id,
            exc,
        )
        return False


def fetch_meal_plan_from_firestore(
    plan_id: str,
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> dict[str, Any] | None:
    """Fetch a meal plan document from ``meal_plans`` keyed by ``plan_id``.

    Args:
        plan_id: Meal plan identifier serving as the Firestore document ID.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        MealPlan dictionary if found in Firestore, else ``None``.
    """
    clean_id = plan_id.strip()
    if not clean_id:
        return None

    client = get_firestore_client()
    if client is None:
        return None

    try:
        doc_ref = client.collection(MEAL_PLANS_COLLECTION).document(clean_id)
        snapshot = doc_ref.get(timeout=timeout)
        if not snapshot.exists:
            return None
        data = snapshot.to_dict()
        return data if isinstance(data, dict) else None
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore read failed for meal_plans/%s; using local fallback: %s",
            clean_id,
            exc,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Unexpected error reading meal_plans/%s from Firestore: %s",
            clean_id,
            exc,
        )
        return None


def save_meal_plan_to_firestore(
    plan_id: str,
    plan_data: dict[str, Any],
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> bool:
    """Write or merge a meal plan document into ``meal_plans`` keyed by ``plan_id``.

    Args:
        plan_id: Meal plan identifier serving as the Firestore document ID.
        plan_data: Serialized ``MealPlan`` dictionary.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        ``True`` if written to Firestore successfully, ``False`` on fallback.
    """
    clean_id = plan_id.strip()
    if not clean_id:
        return False

    client = get_firestore_client()
    if client is None:
        return False

    payload = {
        **plan_data,
        "plan_id": clean_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    try:
        doc_ref = client.collection(MEAL_PLANS_COLLECTION).document(clean_id)
        doc_ref.set(payload, merge=True, timeout=timeout)
        return True
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore write failed for meal_plans/%s; using local fallback: %s",
            clean_id,
            exc,
        )
        return False
    except Exception as exc:
        logger.warning(
            "Unexpected error writing meal_plans/%s to Firestore: %s",
            clean_id,
            exc,
        )
        return False


def update_meal_plan_status_in_firestore(
    plan_id: str,
    status: str,
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> bool:
    """Update a meal plan's HITL status (e.g. ``'confirmed'``) in Firestore.

    Args:
        plan_id: Meal plan identifier in ``meal_plans``.
        status: Target status value (``'draft'`` or ``'confirmed'``).
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        ``True`` if updated in Firestore, ``False`` on fallback.
    """
    clean_id = plan_id.strip()
    if not clean_id:
        return False

    client = get_firestore_client()
    if client is None:
        return False

    payload = {
        "plan_id": clean_id,
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    try:
        doc_ref = client.collection(MEAL_PLANS_COLLECTION).document(clean_id)
        doc_ref.set(payload, merge=True, timeout=timeout)
        return True
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore status update failed for meal_plans/%s: %s",
            clean_id,
            exc,
        )
        return False
    except Exception as exc:
        logger.warning(
            "Unexpected error updating meal_plans/%s status in Firestore: %s",
            clean_id,
            exc,
        )
        return False


def log_analytics_to_firestore(
    user_id: str,
    analytics_entry: dict[str, Any],
    timeout: float = DEFAULT_FIRESTORE_TIMEOUT,
) -> bool:
    """Write a consolidated meal-plan analytics record to ``user_analytics``.

    Args:
        user_id: Identifier of the user whose meal plan was confirmed.
        analytics_entry: Aggregated macro and calorie summary payload.
        timeout: Maximum seconds to wait for the Firestore RPC.

    Returns:
        ``True`` if logged to Firestore, ``False`` if local audit fallback is needed.
    """
    clean_id = user_id.strip() or "default"
    client = get_firestore_client()
    if client is None:
        return False

    timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017
    doc_id = f"{clean_id}_{timestamp_slug}_{uuid.uuid4().hex[:8]}"
    payload = {
        **analytics_entry,
        "user_id": clean_id,
        "logged_at": (
            analytics_entry.get("logged_at") or datetime.now(timezone.utc).isoformat()  # noqa: UP017
        ),
    }
    try:
        doc_ref = client.collection(USER_ANALYTICS_COLLECTION).document(doc_id)
        doc_ref.set(payload, timeout=timeout)
        return True
    except (
        auth_exceptions.GoogleAuthError,
        gcp_exceptions.GoogleAPICallError,
        gcp_exceptions.RetryError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Firestore write failed for user_analytics/%s; using local audit log: %s",
            doc_id,
            exc,
        )
        return False
    except Exception as exc:
        logger.warning(
            "Unexpected error writing user_analytics/%s to Firestore: %s",
            doc_id,
            exc,
        )
        return False
