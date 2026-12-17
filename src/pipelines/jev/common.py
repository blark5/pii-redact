"""Shared by every Jev attempt and by the experiments: the API call with its cost, and sending a ticket's questions.

    from common import ask, send
    answers, req = ask(MODEL, {"ticket": text}, {"q0": Noul(...), ...})   # answers["q0"] -> P(yes) for a Noul
    p = send(state, [(qid, question), ...], on_answers, reqs, [])           # design.py questions; splits if too long

Changing this file changes the code_sha of every attempt, so none of their runs can be resumed afterwards (run.py
refuses). Keep it stable; a helper only one attempt uses belongs in that attempt's folder.

SDK: typesafe-sdk 0.7.6 (docs.typesafe.ai/go/python-sdk). Its retry policy by default retries 408, 429 and 5xx twice,
with backoff, and honours retry-after. Errors left after the retries are raised; run.py records them as api_error.
"""

import dataclasses
from functools import cache

import design as D

from typesafe_sdk import TypeSafeAPIConnectionError, TypeSafeAPIError, TypeSafeClient
from typesafe_sdk import TypeSafeAuthenticationError, TypeSafeNotFoundError, TypeSafePermissionDeniedError

PRICE_PER_INPUT_TOKEN = 0.042 / 1e6     # $, jev-1.14.0 and 1.13.0 (docs.typesafe.ai/go/models); output tokens are free
TICKET_ERRORS = (TypeSafeAPIError, TypeSafeAPIConnectionError)          # this ticket failed: record it, go on
SETUP_ERRORS = (TypeSafeAuthenticationError, TypeSafePermissionDeniedError, TypeSafeNotFoundError)   # stop the run


@cache
def client(model):
    return TypeSafeClient(model=model)  # key from TYPESAFE_API_KEY; a missing key raises TypeSafeError here


def _plain(x):
    if hasattr(x, "model_dump"):
        return x.model_dump(exclude_none=True)
    if dataclasses.is_dataclass(x):
        return dataclasses.asdict(x)
    return x


def ask(model, state, questions):
    """One request: a state and its questions. -> (answers, req).

    answers: {question id: answer}. A Noul's answer is P(yes), a float; a Choice's or Score's is {option: probability};
    a Box's is the SDK's answer as a dict.
    req: what to log and to bill: model, request_id, tokens, cost_usd, and the payload, so any result can be rerun.
    No questions means no request (cost 0). Raises the SDK's errors.
    """
    if not questions:
        return {}, {"model": model, "questions": {}, "answers": {}, "input_tokens": 0, "cost_usd": 0.0}
    r = client(model).system_one(state, questions)
    answers = {}
    for qid, a in r.answers.items():
        if a.type == "noul":
            answers[qid] = a.noul
        elif a.type in ("choice", "score"):
            answers[qid] = dict(a.probabilities)
        else:
            answers[qid] = _plain(a)
    req = {"model": r.model, "request_id": r.request_id,
           "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
           "cost_usd": r.usage.input_tokens * PRICE_PER_INPUT_TOKEN,
           "state": state, "questions": {k: _plain(q) for k, q in questions.items()}, "answers": answers}
    return answers, req


# ---- sending a ticket's questions ----------------------------------------------------------------------------

def to_sdk(q):
    from typesafe_sdk import Noul, NoulCriteria
    kw = {"instructions": q["instructions"]}
    if "criteria" in q:
        kw["criteria"] = NoulCriteria(true=q["criteria"]["true"], false=q["criteria"]["false"])
    return Noul(**kw)


def too_long(e, est):
    """Was the request refused for its size? The API's exact error isn't documented, so: any 413; or a 400 / 422 whose
    message talks about size or limits, or that came back for a request estimated at over 80% of the limit. Anything
    else is a real error, and splitting would not help."""
    status = getattr(e, "status", None) if isinstance(e, TypeSafeAPIError) else None
    words = ("token", "context", "too long", "too large", "too big", "too many", "exceed", "maximum", "limit")
    return status == 413 or (status in (400, 422) and (
        any(w in str(e).lower() for w in words) or est > 0.8 * D.REQUEST_LIMIT))


class MissingAnswers(Exception):
    """The response lacked answers to some questions: the ticket fails (the answers that came back are cached)."""


def send(state, batch, on_answers, reqs, refusals):
    """Ask the whole batch in one request. If it is refused for its size, ask each half the same way. Answers go to
    on_answers as they arrive (so the cache keeps them even if a later half fails). -> {qid: p}"""
    try:
        answers, req = ask(D.MODEL, state, {qid: to_sdk(q) for qid, q in batch})
    except SETUP_ERRORS:
        raise
    except TICKET_ERRORS as e:
        est = D.est_tokens(state) + sum(D.est_tokens(q) for _, q in batch)
        if len(batch) > 1 and too_long(e, est):
            refusals.append(str(e)[:300])
            h = len(batch) // 2
            out = send(state, batch[:h], on_answers, reqs, refusals)
            out.update(send(state, batch[h:], on_answers, reqs, refusals))
            return out
        raise
    reqs.append(req)
    got = [(qid, q) for qid, q in batch if qid in answers]
    on_answers(got, answers)
    if len(got) < len(batch):
        missing = [qid for qid, _ in batch if qid not in answers]
        raise MissingAnswers(f"{len(missing)} of {len(batch)} answers missing, e.g. {missing[:5]}")
    return {qid: answers[qid] for qid, _ in batch}
