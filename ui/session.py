"""Состояние сессии интерфейса: токен, клиент API и единая обработка ошибок API."""

import os
from collections.abc import Callable
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiError, token_role

API_URL = os.environ.get("API_URL", "http://localhost:8080")

_USER_KEYS = ("token", "username", "role", "conversation", "compare", "history_page", "docs_busy")


def client() -> ApiClient:
    """Один клиент на сессию браузера; токен берётся из session_state."""
    api = st.session_state.get("client")
    if api is None:
        api = ApiClient(API_URL)
        st.session_state["client"] = api
    api.token = st.session_state.get("token")
    return api


def sign_in(token: str, username: str) -> None:
    st.session_state["token"] = token
    st.session_state["username"] = username
    st.session_state["role"] = token_role(token)


def sign_out(notice: str | None = None) -> None:
    for key in _USER_KEYS:
        st.session_state.pop(key, None)
    if notice:
        st.session_state["notice"] = notice


def is_admin() -> bool:
    return st.session_state.get("role") == "admin"


def show_error(err: ApiError) -> None:
    """Показывает ошибку API; 401 — выход и форма входа с пояснением."""
    if err.status == 401:
        sign_out("Сессия истекла или токен недействителен. Войдите снова.")
        st.rerun()
    if err.status in (502, 503, 504):
        st.error(f"Сервис недоступен: {err.detail}")
    elif err.status == 403:
        st.error(f"Недостаточно прав: {err.detail}")
    else:
        st.error(err.detail)


def call[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T | None:
    """Вызов API с показом ошибки; при ошибке — `None`."""
    try:
        return fn(*args, **kwargs)
    except ApiError as err:
        show_error(err)
        return None


def service_info() -> dict[str, Any] | None:
    """`GET /info` один раз за сессию (режимы поиска, модели, описание)."""
    info = st.session_state.get("info")
    if info is None:
        info = call(client().info)
        if info is not None:
            st.session_state["info"] = info
    return info


def modes() -> list[dict[str, str]]:
    """Режимы поиска с описаниями из `/info`."""
    info = service_info()
    return list(info["modes"]) if info else []
