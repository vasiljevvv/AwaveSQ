"""Windows Credential Manager adapter using the native Win32 Cred* API.

No plaintext or file-based fallback is provided. On non-Windows systems this
adapter refuses to initialize; another OS needs its own secure-store adapter.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes


_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168
_MAX_CREDENTIAL_BLOB = 2_560


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", _FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


class WindowsCredentialStore:
    """Generic credentials stored in the current Windows user's credential vault."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Windows Credential Manager is available only on Windows.")
        self._api = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
        self._api.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
        self._api.CredWriteW.restype = wintypes.BOOL
        self._api.CredReadW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
        ]
        self._api.CredReadW.restype = wintypes.BOOL
        self._api.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        self._api.CredDeleteW.restype = wintypes.BOOL
        self._api.CredFree.argtypes = [ctypes.c_void_p]
        self._api.CredFree.restype = None

    @staticmethod
    def _target(service: str, account: str) -> str:
        if not isinstance(service, str) or not service.strip():
            raise ValueError("service must be a non-empty string.")
        if not isinstance(account, str) or not account.strip():
            raise ValueError("account must be a non-empty string.")
        target = service.strip() + "/" + account.strip()
        if len(target) > 2_600:
            raise ValueError("Credential target name is too long.")
        return target

    def get_secret(self, service: str, account: str) -> str | None:
        target = self._target(service, account)
        credential = ctypes.POINTER(_CREDENTIALW)()
        if not self._api.CredReadW(
            target, _CRED_TYPE_GENERIC, 0, ctypes.byref(credential)
        ):
            error = ctypes.get_last_error()
            if error == _ERROR_NOT_FOUND:
                return None
            raise OSError(error, "Windows Credential Manager read failed.")
        try:
            item = credential.contents
            raw = ctypes.string_at(item.CredentialBlob, item.CredentialBlobSize)
            return raw.decode("utf-8")
        finally:
            self._api.CredFree(credential)

    def set_secret(self, service: str, account: str, secret: str) -> None:
        target = self._target(service, account)
        if not isinstance(secret, str) or not secret:
            raise ValueError("secret must be a non-empty string.")
        raw = secret.encode("utf-8")
        if len(raw) > _MAX_CREDENTIAL_BLOB:
            raise ValueError("Credential exceeds the Windows 2,560-byte limit.")
        blob = ctypes.create_string_buffer(raw, len(raw))
        credential = _CREDENTIALW()
        credential.Type = _CRED_TYPE_GENERIC
        credential.TargetName = target
        credential.CredentialBlobSize = len(raw)
        credential.CredentialBlob = ctypes.cast(
            blob, ctypes.POINTER(ctypes.c_ubyte)
        )
        credential.Persist = _CRED_PERSIST_LOCAL_MACHINE
        credential.UserName = account
        if not self._api.CredWriteW(ctypes.byref(credential), 0):
            error = ctypes.get_last_error()
            raise OSError(error, "Windows Credential Manager write failed.")

    def delete_secret(self, service: str, account: str) -> None:
        target = self._target(service, account)
        if not self._api.CredDeleteW(target, _CRED_TYPE_GENERIC, 0):
            error = ctypes.get_last_error()
            if error != _ERROR_NOT_FOUND:
                raise OSError(error, "Windows Credential Manager delete failed.")
