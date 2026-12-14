import re, unicodedata
def clean(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " _url_ ", s)
    s = re.sub(r"\d{8,}", " _phone_ ", s)
    return re.sub(r"\s+", " ", s).strip()
