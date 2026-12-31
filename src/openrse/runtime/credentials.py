"""Optional Windows per-user credentials, encrypted at rest with DPAPI.

Environment variables take precedence. Stored credentials are loaded only into
the current process; they never become part of an AppConfig or research record.
"""

import base64
import ctypes
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit


FIXED_CREDENTIAL_ENV_NAMES = ("OPENRSE_API_KEY", "OPENRSE_API_BASE")


def credentials_path() -> Path:
    explicit = os.environ.get("OPENRSE_CREDENTIALS_FILE")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "OpenRSE" / "credentials.json"


def _crypt(data: bytes, *, decrypt: bool = False) -> bytes:
    if os.name != "nt":
        raise ValueError("Persistent encrypted credentials currently require Windows; use environment variables on Linux.")
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    library = ctypes.WinDLL("crypt32", use_last_error=True)
    function = library.CryptUnprotectData if decrypt else library.CryptProtectData
    function.restype = wintypes.BOOL
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.POINTER(Blob),
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target)):
        raise ValueError("Cannot unlock OpenRSE credentials. Run OpenRSE as the Windows user who configured them.")
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        free = ctypes.WinDLL("kernel32").LocalFree
        free.argtypes = [ctypes.c_void_p]
        free.restype = ctypes.c_void_p
        free(target.data)


def save_credentials(key: str, api_base: str, bash: str = "") -> dict:
    if not key.strip():
        raise ValueError("API Key must not be empty.")
    url = urlsplit(api_base)
    if (url.scheme not in {"http", "https"} or not url.netloc or url.username or url.password
            or url.query or url.fragment):
        raise ValueError("Use an API Base URL without credentials, query parameters or fragments.")
    if bash and not Path(bash).is_file():
        raise ValueError("Git Bash executable does not exist.")
    record = {"version": 1, "protection": "windows-dpapi-current-user",
              "api_key_env": FIXED_CREDENTIAL_ENV_NAMES[0], "api_base_env": FIXED_CREDENTIAL_ENV_NAMES[1],
              "api_base": api_base.rstrip("/"), "bash": bash,
              "encrypted_key": base64.b64encode(_crypt(key.strip().encode("utf-8"))).decode("ascii")}
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".credentials-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(path), "protection": record["protection"], "api_key_saved": True,
            "api_request_sent": False}


def load_credentials() -> None:
    path = credentials_path()
    if not path.is_file():
        return
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("version") != 1 or record.get("protection") != "windows-dpapi-current-user":
            raise ValueError("unsupported format")
        # Fixed names keep the persistent provider separate from custom per-config variables.
        if (record.get("api_key_env"), record.get("api_base_env")) != FIXED_CREDENTIAL_ENV_NAMES:
            raise ValueError("unsupported variable names")
        if any(not isinstance(record.get(name, ""), str) for name in ("encrypted_key", "api_base", "bash")):
            raise ValueError("invalid credentials fields")
        if not os.environ.get("OPENRSE_API_KEY"):
            encrypted = base64.b64decode(record["encrypted_key"], validate=True)
            os.environ["OPENRSE_API_KEY"] = _crypt(encrypted, decrypt=True).decode("utf-8")
        for name, value in (("OPENRSE_API_BASE", record.get("api_base")), ("OPENRSE_BASH", record.get("bash"))):
            if value and not os.environ.get(name):
                os.environ[name] = value
    except (KeyError, TypeError, ValueError, OSError):
        raise ValueError("Cannot read persistent OpenRSE credentials. Use the same Windows user or run configure-api again.") from None


def credential_status() -> dict:
    load_credentials()
    return {"path": str(credentials_path()), "saved": credentials_path().is_file(),
            "api_key_configured": bool(os.environ.get("OPENRSE_API_KEY")),
            "api_base_configured": bool(os.environ.get("OPENRSE_API_BASE")),
            "bash_configured": bool(os.environ.get("OPENRSE_BASH")), "api_request_sent": False}
