"""
Cryptographic Primitives for GGRL Permissioned Blockchain.
Uses Ed25519 asymmetric signatures and SHA-256 digests with domain separation.
"""

import hashlib
from typing import Tuple
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.exceptions import InvalidSignature

# Explicit 1-byte domain separation tags
DOMAIN_TX = 0x01
DOMAIN_PREPREPARE = 0x02
DOMAIN_PREPARE = 0x03
DOMAIN_COMMIT = 0x04
DOMAIN_CHECKPOINT = 0x05
DOMAIN_VIEWCHANGE = 0x06
DOMAIN_NEWVIEW = 0x07


def generate_key_pair() -> Tuple[ed25519.Ed25519PrivateKey, str]:
    """Generate Ed25519 private key and return (private_key, public_key_hex)."""
    priv = ed25519.Ed25519PrivateKey.generate()
    pub_bytes = priv.public_key().public_bytes_raw()
    return priv, pub_bytes.hex()


def public_key_to_hex(public_key: ed25519.Ed25519PublicKey) -> str:
    """Serialize an Ed25519 public key to 64-char hex string."""
    return public_key.public_bytes_raw().hex()


def hex_to_public_key(pub_hex: str) -> ed25519.Ed25519PublicKey:
    """Deserialize a 64-char hex string to an Ed25519 public key."""
    raw = bytes.fromhex(pub_hex)
    return ed25519.Ed25519PublicKey.from_public_bytes(raw)


def sha256_hex(data: bytes) -> str:
    """Compute standard SHA-256 digest as hex string."""
    return hashlib.sha256(data).hexdigest()


def sign_message(
    private_key: ed25519.Ed25519PrivateKey,
    domain_tag: int,
    context_bytes: bytes
) -> str:
    """
    Sign a message with mandatory domain separation prefix.
    Payload signed: DOMAIN_TAG (1 byte) || context_bytes
    """
    bound_payload = bytes([domain_tag]) + context_bytes
    sig = private_key.sign(bound_payload)
    return sig.hex()


def verify_signature(
    public_key_hex: str,
    signature_hex: str,
    domain_tag: int,
    context_bytes: bytes
) -> bool:
    """
    Verify Ed25519 signature over DOMAIN_TAG || context_bytes.
    Returns True if valid, False otherwise.
    """
    try:
        pub = hex_to_public_key(public_key_hex)
        sig = bytes.fromhex(signature_hex)
        bound_payload = bytes([domain_tag]) + context_bytes
        pub.verify(sig, bound_payload)
        return True
    except (InvalidSignature, ValueError, Exception):
        return False

