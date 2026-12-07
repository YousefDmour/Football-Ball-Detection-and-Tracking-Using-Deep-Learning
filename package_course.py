"""Create and verify a private portable copy without local environments or caches."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
FILES = ['README.md','START_HERE.html','Run_Video.cmd','Walkthrough.ipynb','requirements.txt',
         'project.py','tracker.py','prepare_demo.py','package_course.py','.gitignore']


def main():
    items = [ROOT/name for name in FILES]
    for folder in ('models','dataset','samples','results','docs','tests'):
        items.extend(p for p in (ROOT/folder).rglob('*') if p.is_file()
                     and p.suffix not in ('.pyc','.cache') and '__pycache__' not in p.parts)
    archive = ROOT/'Football_Course_Portable.zip'
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for p in items:
            z.write(p,'FootballCourse/'+p.relative_to(ROOT).as_posix())
    with ZipFile(archive) as z:
        bad = z.testzip()
        if bad is not None or len(z.namelist())!=len(items):
            raise ValueError('Archive verification failed')
    print(archive,len(items),archive.stat().st_size)


if __name__=='__main__':
    main()
