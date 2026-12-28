import os
import tomllib

SECRETS_PATH = os.path.join(".streamlit", "secrets.toml")


class AyarHatasi(Exception):
    pass


def secrets_oku():
    if not os.path.exists(SECRETS_PATH):
        return {}
    with open(SECRETS_PATH, encoding="utf-8-sig") as f:
        metin = f.read()
    try:
        return tomllib.loads(metin)
    except tomllib.TOMLDecodeError as e:
        raise AyarHatasi(f"{SECRETS_PATH} okunamadı ({e}). Tırnakları ve [başlıkları] kontrol et.") from e
