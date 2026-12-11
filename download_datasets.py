"""Download selected official ADBench datasets and zip them for upload."""
from pathlib import Path
from urllib.request import urlopen, Request
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
FILES = ['6_cardio.npz','2_annthyroid.npz','23_mammography.npz','30_satellite.npz','32_shuttle.npz','13_fraud.npz','16_http.npz']
BASE = 'https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/'
if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    target = root / 'datasets'; target.mkdir(exist_ok=True)
    for name in FILES:
        p = target/name
        if not p.exists():
            temp = p.with_suffix('.tmp')
            with urlopen(Request(BASE+name, headers={'User-Agent':'ADBench-research/2.0'}), timeout=180) as response, temp.open('wb') as out:
                shutil.copyfileobj(response,out)
            if not __import__('zipfile').is_zipfile(temp):
                temp.unlink(); raise ValueError(f'{name}: response is not an NPZ archive; download from GitHub manually')
            temp.replace(p)
        if not __import__('zipfile').is_zipfile(p): raise ValueError(f'{p}: invalid NPZ')
        print(f'{name}: {p.stat().st_size/1048576:.2f} MiB',flush=True)
    archive=root/'ADBench_selected.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for name in FILES: z.write(target/name,name)
    print(f'Upload {archive} ({archive.stat().st_size/1048576:.2f} MiB)')
