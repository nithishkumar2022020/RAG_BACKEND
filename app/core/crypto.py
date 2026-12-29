import base64
import hashlib
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_KEY_VERSION = "v1"
_NONCE_BYTES = 12


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _derive_aes_key(master_secret: str, context: str = "synqra-byok-aes256gcm") -> bytes:
    if not master_secret or not master_secret.strip():
        raise ValueError("BYOK master key must not be empty")
    hkdf = HKDF(
        algorithm=SHA256(),
        length=32,
        salt=b"synqra-scholar-byok-salt-v1",
        info=context.encode("utf-8"),
    )
    return hkdf.derive(master_secret.encode("utf-8"))


def encrypt_secret(plaintext: str, master_secret: str, aad: str = "") -> str:
    if not plaintext:
        raise ValueError("Secret plaintext must not be empty")
    key = _derive_aes_key(master_secret)
    nonce = os.urandom(_NONCE_BYTES)
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(
        nonce,
        plaintext.encode("utf-8"),
        aad.encode("utf-8") if aad else None,
    )
    encoded = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")
    return f"{_KEY_VERSION}:{encoded}"


def decrypt_secret(token: str, master_secret: str, aad: str = "") -> str:
    version, separator, payload = token.partition(":")
    if not separator or version != _KEY_VERSION or not payload:
        raise ValueError("Unsupported or malformed encrypted secret format")
    raw = base64.urlsafe_b64decode(payload.encode("ascii"))
    if len(raw) <= _NONCE_BYTES:
        raise ValueError("Encrypted secret payload is truncated")
    nonce, ciphertext = raw[:_NONCE_BYTES], raw[_NONCE_BYTES:]
    key = _derive_aes_key(master_secret)
    aesgcm = AESGCM(key)
    plaintext = aesgcm.decrypt(
        nonce,
        ciphertext,
        aad.encode("utf-8") if aad else None,
    )
    return plaintext.decode("utf-8")


def mask_api_key(api_key: str) -> str:
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "••••••••"
    return f"{cleaned[:4]}••••{cleaned[-4:]}"
