"""Write one atomic review request after video and log have closed."""
import json
import os
from pathlib import Path
from datetime import datetime

def publish(result):
    log = Path(result['log'])
    target = log.parent / 'reviews'
    target.mkdir(exist_ok=True)
    pending = target / (log.stem + '.pending.json')
    if pending.exists() or pending.with_suffix('').with_suffix('.done.json').exists():
        return
    events = [json.loads(line) for line in log.read_text(encoding='utf8').splitlines() if line.strip()]
    end = next((e for e in reversed(events) if e.get('event')=='end'),{})
    last = [e for e in events if e.get('wave')==result['wave']]
    hits = [{k:e.get(k) for k in ('t','before','after')} for e in last if e.get('event')=='hp_drop']
    payload = dict(result, finished=datetime.now().isoformat(), end=end, hits=hits,
                   combat=[e for e in last if e.get('event')=='performance'])
    tmp = pending.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    os.replace(tmp,pending)
    print('[review]',pending)
    return pending
