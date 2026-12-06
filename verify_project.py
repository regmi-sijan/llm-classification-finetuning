"""Check published source and recorded results without competition data or GPUs."""
import ast
import hashlib
import json
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
notebooks = {}
manifest = json.loads((ROOT / 'docs/final_status.json').read_text())
for path in sorted((ROOT / 'notebooks').glob('*.ipynb')):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source, path.name, 'exec')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['source_sha256'][path.name]
    notebooks[path.stem] = notebook

# Exercise E1's sparse batching and orientation logic on synthetic text.
context = dict(np=np, pd=pd, sp=sp, TfidfVectorizer=TfidfVectorizer,
               StandardScaler=StandardScaler,
               HistGradientBoostingClassifier=HistGradientBoostingClassifier,
               SEED=42, TEXT_LIMIT=8000, CLASSES=np.arange(3))
n = notebooks['llm_e1']
exec(n.cells[3].source.split('assert parse_turns')[0], context)
exec(n.cells[5].source, context)
x = pd.DataFrame({
    'prompt': ['Question topic' + str(i % 9) for i in range(90)],
    'response_a': ['Useful answer' + str(i % 7) for i in range(90)],
    'response_b': ['Alternative summary' + str(i % 5) for i in range(90)],
})
f = context['structure'](x)
fs = context['structure'](context['swap'](x))
m = context['TextClassifier']().fit(x, np.arange(90) % 3, f, fs)
p = m.predict(x.iloc[:11], batch_size=4, numeric=f[:11], numeric_sw=fs[:11])
q = m.predict(context['swap'](x.iloc[:11]), batch_size=4, numeric=fs[:11], numeric_sw=f[:11])
assert p.shape == (11, 3) and np.isfinite(p).all() and np.allclose(p.sum(1), 1)
assert np.allclose(p, q[:, [1, 0, 2]])
m.model.coef_[:] = 0
m.model.intercept_[:] = [-10000, -10001, -10002]
p = m.predict(x.iloc[:2])
assert np.isfinite(p).all() and (p > 0).all() and np.allclose(p.sum(1), 1)

# Check pair packing and label remapping without loading pretrained models.
class Tokenizer:
    cls_token_id = 101
    sep_token_id = 102

for name, budget, prompt_budget, response_budget in [
    ('llm_e2', 384, 64, 158), ('llm_e3', 1024, 128, 446)
]:
    tree = ast.parse(notebooks[name].cells[3].source)
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in ('head_tail', 'PairDataset')]
    env = dict(np=np, Dataset=object, SEED=42, tokenizer=Tokenizer(), MAX_LENGTH=budget,
               y=np.arange(3), parts={
                   'prompt': [list(range(prompt_budget))] * 3,
                   'response_a': [list(range(response_budget))] * 3,
                   'response_b': [list(range(1000, 1000 + response_budget))] * 3})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'pair_checks', 'exec'), env)
    assert len(env['head_tail'](list(range(2000)), response_budget)) == response_budget
    original = env['PairDataset']([0, 1, 2])
    flipped = env['PairDataset']([0, 1, 2], flipped=True)
    for i in range(3):
        assert len(original[i]['input_ids']) == budget
        assert flipped[i]['labels'] == [1, 0, 2][original[i]['labels']]
        assert original[i]['input_ids'] != flipped[i]['input_ids']

results = {name: json.loads((ROOT / 'results' / (name + '_results.json')).read_text())
           for name in ('e1', 'e2', 'e3')}
assert len({r['split_sha256'] for r in results.values()}) == 1
assert results['e1']['status'] == 'succeeded'
assert results['e1']['leaderboard_score'] == manifest['public_leaderboard_log_loss']
assert results['e2']['e2_log_loss'] > results['e1']['validation_log_loss']
assert results['e3']['status'] == 'cancelled' and not results['e3']['training_started']
assert not results['e2']['leaderboard_submitted'] and not results['e3']['leaderboard_submitted']
print('Passed: clean notebooks, source hashes, sparse inference stability, response symmetry,')
print('token budgets, label remapping, shared split and final-model consistency.')
