"""Download the training projects at fixed commits and list their field names -> fields.json"""
import subprocess,os
import re,json,glob,os,collections
def skip(p): return any(x in p.lower() for x in ("/test","/node_modules/","/build/","/dist/","mock"))
SUF=re.compile(r"(DTO|Dto|Entity|Model|Request|Response|VO|Impl|Data|Pojo|Bean|Base|Details|Info)+$")
def java(r):
    for p in glob.glob(r+"/**/*.java",recursive=True):
        if skip(p[len(r):]): continue
        t=open(p,errors="ignore").read(); c=os.path.basename(p)[:-5]
        for m in re.finditer(r"^\s*(?:private|protected|public)\s+(?!static)(?:final\s+)?([\w<>\[\], .?]+?)\s+([a-zA-Z_]\w*)\s*(?:=[^;]*)?;",t,re.M):
            if "static" in m[0] or m[2].isupper(): continue
            ty=m[1].split("<")[0]
            if re.search(r"Service|Repository|Factory|Manager|Handler|Logger|Mapper|Util|Config|Client|Provider|Listener|Validator|Template|Helper",ty): continue
            yield (SUF.sub("",c) or c),m[2]
def frappe(r):
    for p in glob.glob(r+"/**/doctype/**/*.json",recursive=True):
        if skip(p): continue
        try:d=json.load(open(p))
        except Exception: continue
        if isinstance(d,dict) and d.get("doctype")=="DocType":
            for f in d.get("fields",[]):
                if f.get("fieldtype") not in("Section Break","Column Break","Tab Break","HTML","Button","Fold","Heading"): yield d["name"].replace(" ",""),f["fieldname"]
    for p in glob.glob(r+"/**/*.py",recursive=True):   # custom fields
        if "custom_fields" in p or p.endswith("setup.py"):
            for m in re.finditer(r'"fieldname":\s*"(\w+)"',open(p,errors="ignore").read()): yield "",m[1]
def django(r):
    for p in glob.glob(r+"/**/models/**/*.py",recursive=True)+glob.glob(r+"/**/models/*.py",recursive=True):
        c=""
        for l in open(p,errors="ignore"):
            m=re.match(r"class (\w+)",l); c=m[1] if m else c
            m=re.match(r"    (\w+)(?::[^=]+)?\s*=\s*(?:models\.)?\w*(?:Field|ForeignKey)\(",l)
            if m and not m[1].isupper(): yield c,m[1]
def rust(r):
    for p in glob.glob(r+"/crates/**/*.rs",recursive=True):
        if skip(p[len(r):]): continue
        c=""
        for l in open(p,errors="ignore"):
            m=re.match(r"\s*pub struct (\w+)",l); c=m[1] if m else c
            m=re.match(r"\s+(?:pub )?(\w+): [\w:<>&' ]+,\s*$",l)
            if m and c: yield SUF.sub("",c) or c,m[1]
SRC={
"apache_fineract":(java,"6c49f743984440727cedd53a45bb2f0318cad416"),
"spring-projects_spring-petclinic":(java,"3be767b4d6ebde5e331302c546d31a3e6884737c"),
"openmrs_openmrs-core":(java,"29ee09c12267235598a3673779b7a0a7dae23fbd"),
"apache_kafka":(java,"eb0b6455f9abfd86f8ad7df58f0ead7336a5d86a"),
"killbill_killbill":(java,"ff0dfcf7d5406ae31ab88e87e5754ed940f36e36"),
"thingsboard_thingsboard":(java,"5b2d31e9b9ce1012d2c24d53bce9c4b480c6a3ca"),
"shopizer-ecommerce_shopizer":(java,"6a4a0a65a3408ee8f62597b51d1b3aac24b77dee"),
"juspay_hyperswitch":(rust,"9ee4eb7c2324e8e0289c7c277ac103a19588a3ed"),
}
out={}
for r,(f,commit) in SRC.items():
    if not os.path.isdir(r):
        subprocess.run(["git","init","-q",r],check=True)
        subprocess.run(["git","-C",r,"fetch","-q","--depth","1","https://github.com/"+r.replace("_","/",1),commit],check=True)
        subprocess.run(["git","-C",r,"checkout","-q","FETCH_HEAD"],check=True)
    out[r]=sorted(set(f(r))); print(r,len(out[r]))
json.dump(out,open("fields.json","w"))
