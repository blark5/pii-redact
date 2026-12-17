"""Answer cache: one Noul answer per (model, salt, state, question), so no question is paid for twice.

    c = Cache()                                       # cache/answers.jsonl, appended as answers arrive
    sk = c.state_key(model, salt, state)              # once per ticket and variant
    p = c.get(sk, question)                           # None when not cached
    c.put_many(sk, [(question, p), ...])              # after each request

A re-run after a code change, or a later variant that asks an identical question over an identical state, pays only for
questions it hasn't asked before. A variant's `salt` (design.DEFAULTS) is part of the key, so a repeat run (D2r) gets
fresh answers. Changing the policy text changes every state, and so every key.

Keep this cache to synthetic tickets: a long-lived cache of answers about real text may raise a question under
TypeSafe's terms.
"""

import hashlib
import json
from pathlib import Path

from design import canon

PATH = Path(__file__).resolve().parent / "cache" / "answers.jsonl"


class Cache:
    def __init__(self, path=PATH):
        self.path = Path(path)
        self.d = {}
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    self.d[r["k"]] = r["p"]

    @staticmethod
    def state_key(model, salt, state):
        return hashlib.sha256(canon([model, salt, state]).encode()).hexdigest()

    @staticmethod
    def key(state_key, question):
        return hashlib.sha256((state_key + canon(question)).encode()).hexdigest()

    def get(self, state_key, question):
        return self.d.get(self.key(state_key, question))

    def put_many(self, state_key, pairs):
        """pairs: [(question, p)]. Written at once, so a crash loses at most the answers of one request."""
        rows = []
        for q, p in pairs:
            k = self.key(state_key, q)
            self.d[k] = p
            rows.append(json.dumps({"k": k, "p": p}) + "\n")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.writelines(rows)
