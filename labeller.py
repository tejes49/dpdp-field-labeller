"""Guess what kind of personal data a field holds, from its name only.

    python labeller.py customer.mobNo patient.abha_id order.status
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def words(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def normalize(path):
    """customer.homeAddress.pinCode -> 'pin code|home address|customer' (the field, then its two nearest parents)"""
    parts = [words(re.sub(r"\[\d*\]", "", p)) for p in path.split(".")]
    if not parts[-1]:
        return ""  # nothing the model can read, for example Tamil script
    return "|".join([p for p in parts if p][::-1][:3])


# Hand-written rules, used when the model is not sure
NOT=re.compile(r"\b(is|has|have|allow|enable|enabled|disable|disabled|validate|verified|verify|verification|status|count|total|format|template|config|settings?|type|url|path|topic|service|repo|repository|size|length|sent|send|notify|notification|required|regex|pattern|label|section|tab|column|msg|message|error|consent|date|expiry|expires|flag|valid|mode|provider|domain|server|host|port|class|method|query|mask|hash)\b")
RULES=[("AADHAAR",r"\b(aa?dh?aa?r|uidai|uid)\b|aa?dh?aa?r"),("GSTIN",r"\bgst ?in\b|\bgst (no|num|number|id)\b"),("UPI",r"\bupi\b|\bvpa\b|virtual payment address"),
("PAN",r"\bpan\b|permanent account number"),("CARD",r"\b(credit|debit)? ?card ?(no|num|number|holder)\b|\bcvv\b|\bcvc\b"),
("GOVT_ID",r"passport|voter|\bepic\b|driving licen|driver licen|\bdl (no|number)\b|ration card|\buan\b|\besic?\b"),
("HEALTH",r"\babha\b|health id|blood|diagnos|disease|allerg|disabilit|medical|prescription"),("EMAIL",r"\be ?mail\b|email"),
("ONLINE_ID",r"\bip\b|ip addr|\bmac addr|user ?name\b|login id|device id|imei|user agent|cookie"),
("PHONE",r"phone|mobile|\bmob\b|\btel\b|\bcell\b|whats ?app|contact (no|num|number)\b|\bmsisdn\b"),
("DOB",r"\bdob\b|birth ?(date|day)|date ?of ?birth|year of birth|\bage\b"),("BANK_ACCOUNT",r"\bifsc\b|\biban\b|bank (account|acc|ac|acct)\b|\b(account|acc|acct|ac) ?(no|num|number)\b"),
("BIOMETRIC",r"biometric|finger ?print|\biris\b|face (image|template|id)|\bphoto\b|selfie"),("DEMOGRAPHIC",r"gender|\bsex\b|religion|caste|marital|nationality|ethnic"),
("ADDRESS",r"address|\baddr\b|pin ?code|zip ?code|\bcity\b|\bstreet\b|\bdistrict\b|latitude|longitude|\bdoor no\b|landmark"),
("NAME",r"\b(first|last|middle|full|sur|given|family|father|mother|husband|spouse|guardian|nominee|customer|employee|patient|applicant|user|owner|driver|contact|holder|payee|person)s? ?name\b|\bsurname\b")]
RULES=[(k,re.compile(r)) for k,r in RULES]
PERSON=re.compile(r"customer|user|employee|patient|person|applicant|owner|member|contact|student|driver|citizen|nominee|guardian|father|mother|spouse|payer|payee")
def rule_label(text):
    n=text.split("|"); f=n[0]; par=n[1] if len(n)>1 else ""
    if NOT.search(f) and not re.search(r"birth ?date|date ?of ?birth",f): return "NONE"
    for k,r in RULES:
        if r.search(f): return k
    if f=="name" and (not par or PERSON.search(par)): return "NAME"
    return "NONE"


class FieldLabeller:
    def __init__(self, folder=HERE):
        import onnxruntime
        self.config = json.loads((Path(folder) / "config.json").read_text())
        self.ids = {c: i + 1 for i, c in enumerate(self.config["alphabet"])}
        self.session = onnxruntime.InferenceSession(str(Path(folder) / "model.onnx"), providers=["CPUExecutionProvider"])

    def label(self, paths):
        """List of field paths -> list of (label, model confidence, "model" or "rules").

        The model decides when it is at least 60% sure, otherwise the rules do. Names with no a-z or 0-9
        cannot be read and give ("NONE", 0.0, "unreadable").
        """
        n = self.config["max_length"]
        texts = [normalize(p) for p in paths]
        if not texts:
            return []
        x = np.zeros((len(texts), n), dtype=np.int64)
        for r, t in enumerate(texts):
            for c, ch in enumerate((t or "x")[:n]):
                x[r, c] = self.ids[ch]
        out = self.session.run(None, {"chars": x})[0]
        result = []
        for t, p in zip(texts, out):
            label, conf = self.config["labels"][int(p.argmax())], float(p.max())
            if not t:
                result.append(("NONE", 0.0, "unreadable"))
            elif conf >= self.config["model_threshold"]:
                result.append((label, round(conf, 4), "model"))
            else:
                result.append((rule_label(t), round(conf, 4), "rules"))
        return result


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or ["customer.mobNo", "patient.abha_id", "patient.name", "facility.name", "order.status"]
    for name, (label, conf, by) in zip(names, FieldLabeller().label(names)):
        print(f"{name:40} {label:13} {conf:.2f}  {by}")
