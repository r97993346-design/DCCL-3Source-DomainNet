import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
digest=hashlib.sha256((R/'summary.json').read_bytes()+((R/'status.json').read_bytes() if (R/'status.json').exists() else b'')).hexdigest()
p=R/'relay_receipt.json'
x=json.loads(p.read_text()) if p.exists() else {}
(R/'publish_status.json').write_text(json.dumps(dict(state='PUBLISHED' if x.get('digest')==digest else 'PENDING_RELAY',**x),indent=2))
