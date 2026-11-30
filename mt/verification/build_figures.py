"""Collect the five current figures without overwriting publication files."""
from pathlib import Path
from shutil import copy2
ROOT=Path(__file__).resolve().parent
out=ROOT/'generated'/'manuscript_figures'; out.mkdir(parents=True,exist_ok=True)
for stage,names in [('v06',('cable','recovery')),('v07',('geometry','timing','bridge'))]:
    for name in names: copy2(ROOT/'generated'/stage/f'{name}.pdf',out/f'{name}.pdf')
print('Five current figures collected in',out)
