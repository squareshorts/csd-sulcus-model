"""Guard the documented simulation entry points and their archived configurations."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('run_v07', ROOT / 'scripts/run_v07.py')
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)

@pytest.mark.parametrize('stage,count', [('priority',29), ('paired_refinement',9), ('doubled_restriction',7), ('timing_refinement',10)])
def test_stage_matches_archived_configurations(stage, count):
    tasks = DRIVER.task_list(stage)
    archived = {r['name']: r for r in map(json.loads, (ROOT / 'results/v07' / (stage+'.jsonl')).read_text().splitlines())}
    assert len(tasks) == len(archived) == count
    assert {c['name'] for c in tasks} == set(archived)
    for c in tasks:
        row = archived[c['name']]
        assert row['status'] == 'ok'
        assert all(row[k] == v for k,v in c.items()), c['name']
        assert (ROOT / 'results/v07' / (c['name']+'.npz')).is_file()
