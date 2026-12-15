"""Validation-only exercise of the exact rigour helpers used by make eval."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from eval.dev_select import build_dev_dataset
from eval.metrics import CLASSES, evaluation_rigour, render_rigour
from kya import policy
from kya.model import DATA_DIR, train


@threadpool_limits.wrap(limits=1)
def run(data_dir=DATA_DIR, out_json=Path('eval/dev_rigour.json'), log=print):
    X, metas, split, histories, key = build_dev_dataset(data_dir)
    model = train(X, metas, split, mandate_key=key, histories=histories, log=lambda _: None)
    ix = np.array([split[m['session_id']] == 'val' for m in metas])
    val = [m for m, yes in zip(metas, ix) if yes]
    probs, p = model.predict_batch(X[ix])
    acts = [policy.decide(float(q), m['decision_amount_inr'], m['mandate_codes']).action for q, m in zip(p, val)]
    trained = {m['framework'] for m in metas if split[m['session_id']] == 'train'}
    r = evaluation_rigour([m['account_id'] for m in val], [m['framework'] for m in val],
                          {m['framework'] for m in val} - trained, [m['agent_class'] for m in val],
                          [CLASSES[i] for i in probs.argmax(axis=1)], probs,
                          [m['is_fraud'] for m in val], p, acts, [m['amount_inr'] for m in val])
    r['split'] = 'val'
    r['calibration_caveat'] = 'Validation was used for calibration: descriptive, not an unbiased calibration estimate.'
    Path(out_json).write_text(json.dumps(r, indent=2) + '\n')
    log(json.dumps(r['bootstrap']['all'], indent=2))
    log(render_rigour(r))
    log(f'Wrote {out_json}; val only, no test features or predictions.')
    return r


if __name__ == '__main__':
    run()
