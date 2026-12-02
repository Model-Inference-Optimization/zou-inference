from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent.parent
manifest=json.loads((root/'实验记录/MANIFEST.json').read_text())
for row in manifest['files']:
 p=root/row['path']
 if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink():
  raise SystemExit('Unsafe path')
 with p.open('rb') as stream:h=hashlib.file_digest(stream,'sha256').hexdigest()
 if p.stat().st_size!=row['bytes'] or h!=row['sha256']:
  raise SystemExit('File differs: '+row['path'])
for row in manifest['large_files']:
 if not (root/row['path']).is_file():raise SystemExit('Missing file note')
print(json.dumps({'verified_files':len(manifest['files']),'large_file_notes':len(manifest['large_files']),'passed':True}))
