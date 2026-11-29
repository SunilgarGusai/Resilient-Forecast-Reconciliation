from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
m=json.loads((p/"SHA256_MANIFEST.json").read_text())
for name,h in m.items():
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
print("Verified",len(m),"snapshot files")
