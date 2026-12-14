import base64
import binascii
import os
from hashlib import sha256
from typing import Optional

from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad

IV_BYTES = 16


def _key(license_key: str) -> bytes:
    return sha256(license_key.encode("utf-8")).digest()


def seal(plaintext: str, license_key: str) -> str:
    iv = os.urandom(IV_BYTES)
    cipher = AES.new(_key(license_key), AES.MODE_CBC, iv)
    return base64.b64encode(iv + cipher.encrypt(pad(plaintext.encode("utf-8"), AES.block_size))).decode("ascii")


def open_sealed(blob: str, license_key: str) -> Optional[str]:
    if not blob or not license_key:
        return None
    try:
        data = base64.b64decode(blob, validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(data) <= IV_BYTES or (len(data) - IV_BYTES) % AES.block_size:
        return None
    try:
        cipher = AES.new(_key(license_key), AES.MODE_CBC, data[:IV_BYTES])
        return unpad(cipher.decrypt(data[IV_BYTES:]), AES.block_size).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
