# ragkit/logging_utils.py
import json, logging, sys, time

log = logging.getLogger("ragkit")
log.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter('%(message)s'))
if not log.handlers:
    log.addHandler(handler)

def jlog(event: str, **kw):
    log.info(json.dumps({"event": event, **kw}))

class Timer:
    def __init__(self, name): self.name, self.t0 = name, None
    def __enter__(self): self.t0 = time.time(); return self
    def __exit__(self, exc_type, exc, tb):
        jlog("timing", name=self.name, seconds=round(time.time()-self.t0, 3))
