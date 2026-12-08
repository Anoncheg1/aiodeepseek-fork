from __future__ import annotations

import base64
import json
import random
import time
from typing import Dict, Optional, Any
import uuid
import aiohttp

from aiodeepseek.data.constants import BASE_URL, COMPLETION_PATH, HEADERS
from aiodeepseek.data.device_ids import get_device_id
from aiodeepseek.http import _config
from aiodeepseek.log import _log_request, _log_response, _log_str
from aiodeepseek.pow.pow import solve_pow
from aiodeepseek.types.exceptions import DeepSeekError, raise_for_api_response
from aiodeepseek.types.exceptions._classes import PowNotSolvedError

class _BaseClient:
    """Base HTTP client for the DeepSeek API.

    Manages a single ``aiohttp.ClientSession`` and provides shared helpers
    for proof-of-work challenges and chat session creation.  All higher-level
    clients in the hierarchy inherit from this class and therefore always have
    access to ``_session``, ``_timeout``, and the PoW helpers.

    Args:
        timeout: Default total timeout in seconds applied to every request.
            ``None`` means no timeout.
        device_id: Stable device identifier sent to the API.  A random one is
            chosen from the built-in pool when not provided.
    """

    def __init__(
        self,
        timeout: Optional[float] = None,
        device_id: Optional[str] = None,
        shumei_device_id: Optional[str] = None,
    ) -> None:
        self._timeout: Optional[float] = timeout
        self._device_id: str = device_id or str(uuid.uuid4())
        self._shumei_device_id = device_id or get_device_id()
        self._session: Optional[aiohttp.ClientSession] = None
        self._rangers_id: str = str(random.randint(10**18, 10**19 - 1))
        self._validated_tokens: set[str] = set()

    def _aiohttp_timeout(self, timeout: Optional[float]) -> Optional[aiohttp.ClientTimeout]:
        """Convert a float *timeout* to ``aiohttp.ClientTimeout``, or ``None``."""
        return aiohttp.ClientTimeout(total=timeout) if timeout is not None else None

    def _effective_timeout(self, timeout: Optional[float]) -> Optional[float]:
        """Return *timeout* when given, otherwise fall back to the instance default."""
        return timeout if timeout is not None else self._timeout

    async def open(self) -> None:
        """Open the underlying ``aiohttp.ClientSession``."""
        self._session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(enable_cleanup_closed=True)
        )

    async def close(self) -> None:
        """Close the underlying ``aiohttp.ClientSession`` if it is open."""
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> _BaseClient:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @staticmethod
    async def _read_json(resp: aiohttp.ClientResponse, label: str) -> dict:
        """Read the response body, log it when DEV_MODE is on, and return parsed JSON.

        In DEV_MODE reads the raw text so it can be logged verbatim before parsing.
        Outside DEV_MODE reads text only on non-200 status (for the error message)
        and delegates parsing to ``aiohttp`` otherwise — avoiding an unnecessary
        ``resp.text()`` call on every successful response.

        Must be awaited inside the response context manager.

        Args:
            resp: Active ``aiohttp.ClientResponse`` inside its context manager.
            label: Short tag passed to :func:`_log_response` as the ``<<<`` banner.

        Returns:
            Parsed JSON response body as a dict.

        Raises:
            DeepSeekError: On non-200 HTTP status or a non-JSON response body.
        """
        if _config._DEV_MODE:
            raw = await resp.text()
            _log_response(label, resp.status, resp.headers, raw)
            if resp.status != 200:
                raise DeepSeekError(f"HTTP {resp.status}: {raw[:400]}", resp.status)
            try:
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                raise DeepSeekError(f"{label} non-JSON body: {raw[:400]}") from exc
        else:
            if resp.status != 200:
                raw = await resp.text()
                raise DeepSeekError(f"HTTP {resp.status}: {raw[:400]}", resp.status)
            try:
                return await resp.json(content_type=None)
            except json.JSONDecodeError as exc:
                raise DeepSeekError(f"{label} non-JSON response") from exc

    async def _fetch_user_info(
        self,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Call GET /api/v0/users/current, print user info, return biz_data.

        Used for token validation + debugging. The server echoes the same
        token back in `biz_data.token` — this is NOT a token exchange.
        """
        fetch_path = "/api/v0/users/current"
        url = BASE_URL + fetch_path
        assert self._session is not None, "Session not started"
        assert self.token is not None, "No Token"

        effective = self._effective_timeout(timeout)
        req_headers = {**HEADERS, "Authorization": f"Bearer {self.token}",
                       }
        if self._device_id:
            req_headers["x-device-id"] = self._device_id
            req_headers["x-device-model"] = ""

        _log_request("FETCH USER INFO REQUEST", url, req_headers, None)

        async with self._session.get(
            url,
            headers=req_headers,
            timeout=self._aiohttp_timeout(effective),
        ) as resp:
            data = await self._read_json(resp, "FETCH USER INFO RESPONSE")

        raise_for_api_response("fetch_user_info", data)

        biz_data = data["data"]["biz_data"]

        # ---- print to stdout --------------------------------------------
        _log_str(
            "[aiodeepseek] user info:"
            f" id={biz_data.get('id')!r}"
            f" email={biz_data.get('email')!r}"
            f" status={biz_data.get('status')!r}"
            f" minor_mode={biz_data.get('minor_mode_status')!r}"
            f" need_birthday={biz_data.get('need_birthday')!r}"
        )

        return biz_data

    async def fetch_chat_status(self, timeout: Optional[float] = None):
        "Send without body"
        chat_status_path = "/api/v0/chat/status"
        url = BASE_URL + chat_status_path
        assert self._session is not None, "Session not started"
        assert self.token is not None, "No Token"

        effective = self._effective_timeout(timeout)
        req_headers = {**HEADERS,
                       "Authorization": f"Bearer {self.token}",
                       }
        if self._device_id:
            req_headers["x-device-id"] = self._device_id
            req_headers["x-device-model"] = ""

        _log_request("FETCH CHAT STATUS REQUEST", url, req_headers, None)

        async with self._session.get(
            url,
            headers=req_headers,
            timeout=self._aiohttp_timeout(effective),
        ) as resp:
            data = await self._read_json(resp, "FETCH CHAT STATUS RESPONSE")

        raise_for_api_response("fetch_chat_status", data)

        biz_data = data["data"]["biz_data"]

        _log_str("f[aiodeepseek] chat status: {biz_data}")


    async def create_chat_session(
        self,
        timeout: Optional[float] = None,
    ) -> str:
        """Initialize a DeepSeek chat session and return its id.
        Without pow challange

        Args:
            token: Valid userToken (same one used for /users/current).
            timeout: Per-call timeout override; falls back to instance default.


        Returns:
            Chat session id string.

        Raises:
            DeepSeekError: If the API returns a non-zero status code.
        """
        assert self._session is not None, "Session not started"

        # ---- create session using the same token ------------------------
        create_path = "/api/v0/chat_session/create"
        url = BASE_URL + create_path
        effective = self._effective_timeout(timeout)

        req_headers: Dict[str, str] = {
            **HEADERS,
            "Authorization": f"Bearer {self.token}",
        }
        if self._device_id:
            req_headers["x-device-id"] = self._device_id
            req_headers["x-device-model"] = ""
        req_body: Dict[str, int] = None # {"character_id": 1}

        _log_request("CREATE SESSION REQUEST", url, req_headers, req_body)

        async with self._session.post(
            url,
            json=req_body,
            headers=req_headers,
            timeout=self._aiohttp_timeout(effective),
        ) as resp:
            data = await self._read_json(resp, "CREATE SESSION RESPONSE")

        raise_for_api_response("create_session", data)

        # data["data"]["biz_data"]["chat_session"]["current_message_id"]
        return data["data"]["biz_data"]["chat_session"]["id"]


    async def delete_all(self, timeout: Optional[float] = None):
        url = BASE_URL + "/api/v0/chat_session/delete_all"
        req_headers: Dict[str, str] = {
            **HEADERS,
            "Authorization": f"Bearer {self.token}",
        }
        if self._device_id:
            req_headers["x-device-id"] = self._device_id
            req_headers["x-device-model"] = ""

        effective = self._effective_timeout(timeout)
        _log_request("DELETE ALL POST", url, req_headers)
        async with self._session.post(
            url,
            headers=req_headers,
            timeout=self._aiohttp_timeout(effective),
        ) as resp:
            _log_str(f"delete_all: {resp}")

    async def delete_chat_session(
        self,
        timeout: Optional[float] = None,
    ) -> str:
        """Initialize a DeepSeek chat session and return its id.

        Args:
            token: Valid userToken (same one used for /users/current).
            timeout: Per-call timeout override; falls back to instance default.

        Returns:
            Chat session id string.

        Raises:
            DeepSeekError: If the API returns a non-zero status code.
        """
        assert self._session is not None, "Session not started"

        delete_path = "/api/v0/chat_session/delete"
        url = BASE_URL + delete_path

        effective = self._effective_timeout(timeout)
        req_headers: Dict[str, str] = {
            **HEADERS,
            "Authorization": f"Bearer {self.token}",
        }
        if self._device_id:
            req_headers["x-device-id"] = self._device_id
            req_headers["x-device-model"] = ""

        req_body: Dict[str, list[str]] = {"chat_session_ids": [self._session_id]}

        _log_request("DELETE SESSION REQUEST", url, req_headers, req_body)

        async with self._session.post(
            url,
            json=req_body,
            headers=req_headers,
            timeout=self._aiohttp_timeout(effective),
        ) as resp:
            data = await self._read_json(resp, "DELETE SESSION RESPONSE")

        raise_for_api_response("delete_session", data)

        assert data["code"] == 0

    async def create_chat_session_spec(self, timeout: Optional[float] = None):
        """Create a new chat conversation via POST /api/v0/chat/conversations
        and assign it to self._session_id.
        Enforce a new chat, when parent_message_id should set to None.

        Args:
            token: Valid userToken (same one used for /users/current).
            timeout: Per-call timeout override; falls back to instance default.
        Returns:
            Chat session/conversation id string.
        Raises:
            DeepSeekError: If the API returns a non-zero status code.
        """
        assert self._session is not None, "Session not started"

        # ---- validate token once and print user info --------------------
        # await self._fetch_user_info(timeout=timeout)
        await self.delete_chat_session(timeout=timeout)

        # ---- create session using the same token ------------------------
        effective = self._effective_timeout(timeout)
        # url = BASE_URL + "/api/v0/chat/conversations"
        # req_headers: Dict[str, str] = {
        #     **HEADERS,
        #     "Authorization": f"Bearer {self.token}",
        # }
        # if self._device_id:
        #     req_headers["x-device-id"] = self._device_id
        #     req_headers["x-device-model"] = ""

        # req_body: Dict[str, int] = None # {"character_id": 1}

        # _log_request("CREATE SESSION-SPEC REQUEST", url, req_headers, req_body)

        # async with self._session.post(
        #     url,
        #     json=req_body,
        #     headers=req_headers,
        #     timeout=self._aiohttp_timeout(effective),
        # ) as resp:
        #     _log_str(f"create_session-spec: {resp}")

        self._session_id = await self.create_chat_session(timeout=timeout)

        _log_str(f"set self._session_id to {self._session_id}")

    async def _get_pow_challenge(
        self,
        token: str,
        target_path: str = COMPLETION_PATH,
        timeout: Optional[float] = None,
    ) -> dict:
        """Fetch a fresh proof-of-work challenge from the server.

        Args:
            token: Valid bearer token.
            target_path: API path the PoW will be consumed by.
            timeout: Per-call timeout override; falls back to the instance default.

        Returns:
            Challenge dict with ``salt``, ``expire_at``, ``difficulty``,
            ``challenge``, ``algorithm``, and ``signature``.

        Raises:
            DeepSeekError: If the API returns a non-zero status code.
        """
        assert self._session is not None, "Session not started"
        effective = self._effective_timeout(timeout)
        url = BASE_URL + "/api/v0/chat/create_pow_challenge"
        req_headers: Dict[str, str] = {**HEADERS, "Authorization": f"Bearer {token}"}
        if self._device_id:
            req_headers["x-device-id"] = self._device_id
            req_headers["x-device-model"] = ""

        req_body: Dict[str, str] = {"target_path": target_path}

        _log_request("POW CHALLENGE REQUEST", url, req_headers, req_body)

        async with self._session.post(
            url,
            json=req_body,
            headers=req_headers,
            timeout=self._aiohttp_timeout(effective),
        ) as resp:
            data = await self._read_json(resp, "POW CHALLENGE RESPONSE")

        raise_for_api_response("pow_challenge", data)

        ch = data["data"]["biz_data"]
        return ch.get("challenge", ch)

    async def _build_pow_header(
        self,
        token: str,
        target_path: str = COMPLETION_PATH,
        timeout: Optional[float] = None,
    ) -> str:
        """Solve the PoW challenge and return the base64-encoded header value.

        Fetches a fresh challenge, calls the solver, and encodes the solution
        as a base64 JSON blob suitable for the ``X-DS-PoW-Response`` header.

        Args:
            token: Valid bearer token used to fetch the challenge.
            target_path: API path the PoW will be consumed by.
            timeout: Per-call timeout override; falls back to the instance default.

        Returns:
            Base64-encoded JSON string.

        Raises:
            DeepSeekError: If the solver does not converge within the difficulty limit.
        """
        ch = await self._get_pow_challenge(token, target_path, timeout)
        salt: str = ch["salt"]
        expire_at: str = ch["expire_at"]
        difficulty: int = int(ch["difficulty"])
        challenge_hex: str = ch["challenge"]

        nonce: int = solve_pow(f"{salt}_{expire_at}_", challenge_hex, difficulty)
        if nonce < 0:
            raise PowNotSolvedError(
                salt=salt,
                expire_at=expire_at,
                difficulty=difficulty,
                challenge=challenge_hex,
                algorithm=ch.get("algorithm", ""),
                signature=ch.get("signature", ""),
            )

        payload = json.dumps(
            {
                "algorithm": ch.get("algorithm", "DeepSeekHashV1"),
                "challenge": challenge_hex,
                "salt": salt,
                "signature": ch.get("signature", ""),
                "answer": nonce,
                "target_path": target_path,
            },
            separators=(",", ":"),
        ).encode()

        return base64.b64encode(payload).decode()
