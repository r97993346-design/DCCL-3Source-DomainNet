
import json
import sys
from pathlib import Path
from PIL import Image, ImageFile

root = Path(sys.argv[1])
report_path = Path(sys.argv[2])
extensions = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp','.ppm','.pgm'}
files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in extensions)
assert files
tolerated, failed = [], []
for path in files:
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with Image.open(path) as image:
            image.convert('RGB')
    except (OSError, ValueError) as error:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            with Image.open(path) as image:
                image.convert('RGB')
        except (OSError, ValueError) as exc:
            failed.append({'path':str(path.relative_to(root)), 'error':str(exc)})
        else:
            tolerated.append({'path':str(path.relative_to(root)), 'strict_decode_error':str(error)})
report = {'images':len(files), 'tolerated':tolerated, 'failed':failed, 'status':'PASS' if not failed else 'FAIL'}
report_path.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({'images':len(files),'tolerated':len(tolerated),'failed':len(failed)}),flush=True)
sys.exit(bool(failed))
