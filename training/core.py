import re, random, json
LABELS=["NONE","AADHAAR","PAN","GSTIN","UPI","PHONE","EMAIL","NAME","ADDRESS","DOB","BANK_ACCOUNT","CARD","GOVT_ID","HEALTH","BIOMETRIC","DEMOGRAPHIC","ONLINE_ID"]
def words(s):
    s=re.sub(r"([a-z0-9])([A-Z])",r"\1 \2",s); s=re.sub(r"([A-Z]+)([A-Z][a-z])",r"\1 \2",s)
    return re.sub(r"[^a-z0-9]+"," ",s.lower()).strip()
def normalize(path):
    """customer.homeAddress.pinCode -> 'pin code|home address|customer' (field first, then its two nearest parents)"""
    parts=[words(re.sub(r"\[\d*\]","",p)) for p in path.split(".")]
    if not parts[-1]: return ""        # no a-z or 0-9 in the field name, for example Tamil script: the model cannot read it
    return "|".join([p for p in parts if p][::-1][:3])

# ---------------- regex baseline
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
def regex_label(path):
    n=normalize(path).split("|"); f=n[0]; par=n[1] if len(n)>1 else ""
    if NOT.search(f) and not re.search(r"birth ?date|date ?of ?birth",f): return "NONE"
    for k,r in RULES:
        if r.search(f): return k
    if f=="name" and (not par or PERSON.search(par)): return "NAME"
    return "NONE"
def score(rows,pred):
    tp=sum(r["label"]!="NONE" and p==r["label"] for r,p in zip(rows,pred)); fp=sum(p!="NONE" and p!=r["label"] for r,p in zip(rows,pred)); fn=sum(r["label"]!="NONE" and p!=r["label"] for r,p in zip(rows,pred))
    pr=tp/max(1,tp+fp); rc=tp/max(1,tp+fn); acc=sum(p==r["label"] for r,p in zip(rows,pred))/len(rows)
    return dict(accuracy=round(100*acc,1),precision=round(100*pr,1),recall=round(100*rc,1),f1=round(200*pr*rc/max(1e-9,pr+rc),1),n=len(rows))
def path(r): return (r["parent"]+"." if r["parent"] else "")+r["name"]
