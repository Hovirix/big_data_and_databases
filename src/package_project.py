"""Package the report-ready analysis and native workflows; no Blackboard submission."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
def package(destination=None):
    destination=Path(destination) if destination else ROOT/'telco-analysis.zip'
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(ROOT.rglob('*')):
            if not file.is_file() or file.name in ['.DS_Store','.lock','.knimeLock']:continue
            if file.resolve()==destination.resolve() or file.suffix=='.zip':continue
            relative=file.relative_to(ROOT)
            if any(p in ['.git','.direnv','.venv','__pycache__','working'] for p in relative.parts):continue
            z.write(file,Path(ROOT.name)/relative)
    with zipfile.ZipFile(destination) as z:
        if z.testzip() is not None:raise ValueError('Package CRC check failed')
    print(destination, f'({destination.stat().st_size/1024**2:.1f} MB)')
    return destination
if __name__=='__main__':package()
