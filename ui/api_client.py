"""Тонкий клиент HTTP API сервиса: интерфейс общается с сервисом только через него."""

import base64
import json
from typing import Any

import httpx

Json = dict[str, Any]

_DEFAULT_TIMEOUT = httpx.Timeout(15.0)
_SLOW_TIMEOUT = httpx.Timeout(15.0, read=120.0)


class ApiError(Exception):
    """Ошибка API: HTTP-статус и текст `detail` для показа пользователю."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _error_detail(response: httpx.Response) -> str:
    """Текст ошибки из ответа: строка `detail`, список ошибок валидации или тело как есть."""
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if detail is None:
        return response.text.strip() or response.reason_phrase
    if isinstance(detail, list):
        parts = []
        for item in detail:
            loc = [str(p) for p in item.get("loc", []) if p not in ("body", "query")]
            parts.append(f"{'.'.join(loc)}: {item.get('msg', '')}" if loc else item.get("msg", ""))
        return "; ".join(parts)
    text = str(detail)
    if "document_id" in body:
        text += f" (документ #{body['document_id']})"
    return text


def token_role(token: str) -> str:
    """Роль из JWT, чтобы показывать или прятать действия администратора; подпись и права
    проверяет API. Нечитаемый токен — `user`."""
    try:
        payload = token.split(".")[1]
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError):
        return "user"
    role = data.get("role") if isinstance(data, dict) else None
    return role if isinstance(role, str) else "user"


class ApiClient:
    """Вызовы API; любой ответ не 2xx и сбой соединения — `ApiError`."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._http = httpx.Client(
            base_url=self.base_url, timeout=_DEFAULT_TIMEOUT, transport=transport
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            response = self._http.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException:
            raise ApiError(504, "API не ответил вовремя, попробуйте ещё раз") from None
        except httpx.RequestError as exc:
            raise ApiError(503, f"нет связи с API {self.base_url} ({exc})") from None
        if response.is_error:
            raise ApiError(response.status_code, _error_detail(response))
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def login(self, username: str, password: str) -> str:
        """Получает токен (форма OAuth2) и запоминает его в клиенте."""
        self.token = None
        data = self._request(
            "POST", "/auth/token", data={"username": username, "password": password}
        )
        self.token = str(data["access_token"])
        return self.token

    def register(self, username: str, password: str) -> Json:
        return self._request(
            "POST", "/auth/register", json={"username": username, "password": password}
        )

    def info(self) -> Json:
        return self._request("GET", "/info")

    def _ask(self, path: str, question: str, mode: str, k: int) -> Json:
        body = {"question": question, "mode": mode, "k": k}
        return self._request("POST", path, json=body, timeout=_SLOW_TIMEOUT)

    def forward(self, question: str, mode: str, k: int) -> Json:
        return self._ask("/forward", question, mode, k)

    def retrieve(self, question: str, mode: str, k: int) -> Json:
        return self._ask("/retrieve", question, mode, k)

    def history(
        self,
        *,
        mode: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        q: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Json:
        filters = {"mode": mode, "date_from": date_from, "date_to": date_to, "q": q}
        params: dict[str, str | int] = {k: v for k, v in filters.items() if v}
        params |= {"limit": limit, "offset": offset}
        return self._request("GET", "/history", params=params)

    def clear_history(self, *, everything: bool = False) -> Json:
        params = {"all": "true"} if everything else {}
        return self._request("DELETE", "/history", params=params)

    def stats(self) -> Json:
        return self._request("GET", "/stats")

    def documents(self, *, limit: int = 100, offset: int = 0) -> Json:
        return self._request("GET", "/documents", params={"limit": limit, "offset": offset})

    def upload(self, filename: str, content: bytes) -> Json:
        files = {"file": (filename, content)}
        return self._request("POST", "/documents", files=files, timeout=_SLOW_TIMEOUT)

    def delete_document(self, document_id: int) -> None:
        self._request("DELETE", f"/documents/{document_id}")

    def experiments(self, *, limit: int = 100, offset: int = 0) -> Json:
        return self._request("GET", "/experiments", params={"limit": limit, "offset": offset})

    def experiment_metrics(self, experiment_id: int) -> list[Json]:
        return self._request("GET", f"/experiments/{experiment_id}/metrics")

    def compare(self, metric: str, group: str) -> list[Json]:
        return self._request("GET", "/models/compare", params={"metric": metric, "group": group})
