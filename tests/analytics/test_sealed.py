import base64
from hashlib import sha256

from Crypto.Cipher import AES
from Crypto.Util.Padding import pad

from backend.app.analytics import sealed

LICENCE = "czg_test_mana_example"


def test_round_trip_keeps_unicode():
    text = '{"value":"£4,120 — Solar Panel 400"}'
    assert sealed.open_sealed(sealed.seal(text, LICENCE), LICENCE) == text


def test_each_seal_uses_a_fresh_iv():
    assert sealed.seal("same", LICENCE) != sealed.seal("same", LICENCE)


def test_wrong_key_or_damaged_blob_opens_to_none():
    blob = sealed.seal('{"a":1}', LICENCE)
    assert sealed.open_sealed(blob, "another licence") is None
    assert sealed.open_sealed(blob[:-4], LICENCE) is None
    assert sealed.open_sealed("not base64 !!", LICENCE) is None
    assert sealed.open_sealed("", LICENCE) is None
    assert sealed.open_sealed(blob, "") is None


def test_opens_the_layout_php_openssl_writes():
    iv = bytes(range(16))
    cipher = AES.new(sha256(LICENCE.encode()).digest(), AES.MODE_CBC, iv)
    blob = base64.b64encode(iv + cipher.encrypt(pad(b'{"facts":[]}', 16))).decode()
    assert sealed.open_sealed(blob, LICENCE) == '{"facts":[]}'
