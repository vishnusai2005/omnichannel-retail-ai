"""Build a private, portable demonstration archive without the raw event file."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root=Path.cwd()
dest=root.parent/'Journey-Lab-demo.zip'
with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=5) as z:
    for section in ['backend','database','docs','evaluation','feature_engineering','models','reports','scripts','spark_jobs','tests','training','frontend','checkpoints','experiments','data']:
        for f in Path(section).rglob('*'):
            if not f.is_file() or set(f.parts)&{'__pycache__','node_modules','dist','.DS_Store','artifacts'}:continue
            if section=='data' and f.name!='gallery.json':continue
            if section=='experiments' and (f.suffix!='.json' and f.name!='training.log' or f.name=='run_ids.json'):continue
            if section=='checkpoints' and f.suffix=='.state':continue
            z.write(f,root.name+'/'+str(f))
    for f in root.iterdir():
        if f.is_file() and f.name not in ['.env','.DS_Store']:z.write(f,root.name+'/'+f.name)
with ZipFile(dest) as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.endswith('/gallery.json')])==64
    print('Archive verified',len(z.namelist()),dest.stat().st_size)
