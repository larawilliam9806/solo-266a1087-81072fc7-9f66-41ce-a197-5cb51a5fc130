"""Timeout / concurrency fallback behaviour of the async speculative decoder.

These tests drive ``speculative_decode_async`` directly (via ``asyncio.run``,
no pytest-asyncio needed) and cover:

* draft slower than the wait limit -> aborted, greedy fallback, output still
  identical to plain greedy decoding;
* draft slot busy -> ``quota_exhausted`` rounds, slot recovery afterwards;
* the slot is released only after the draft call has actually ended;
* late candidates are discarded and never counted;
* mixed ok/timeout rounds and metric accounting.
"""

from __future__ import annotations

import asyncio
import random

import pytest

from app.decoding import (
    DRAFT_STATUS_OK,
    DRAFT_STATUS_QUOTA_EXHAUSTED,
    DRAFT_STATUS_TIMEOUT,
    greedy_decode,
    speculative_decode_async,
)
from app.models import (
    EOS_ID,
    VOCAB_SIZE,
    DraftModel,
    TargetModel,
    build_tables,
)


@pytest.fixture(scope="module")
def models() -> tuple[DraftModel, TargetModel]:
    draft_table, target_table = build_tables()
    return DraftModel(table=draft_table), TargetModel(table=target_table)


def _random_prompts(count: int, seed: int = 31) -> list[list[int]]:
    rng = random.Random(seed)
    return [
        [rng.randrange(VOCAB_SIZE) for _ in range(rng.randrange(1, 9))]
        for _ in range(count)
    ]


# ---------------------------------------------------------------------------
# 1. Draft slower than the wait limit: abort + greedy fallback.
# ---------------------------------------------------------------------------

def test_timeout_every_round_falls_back_and_matches_greedy(models):
    draft, target = models
    for prompt in _random_prompts(8):
        for gamma in (1, 2, 4):
            res = asyncio.run(speculative_decode_async(
                draft, target, prompt, 24, gamma,
                draft_timeout_s=0.01,          # 10 ms wait limit
                draft_semaphore=asyncio.Semaphore(1),
                draft_latency_s=0.2,           # draft needs 200 ms -> always late
            ))
            ref = greedy_decode(target, prompt, 24)
            # tokens and stop reason identical to the greedy interface
            assert res.token_ids == ref.token_ids
            assert res.stop_reason == ref.stop_reason
            # every round skipped drafting with the timeout reason
            assert res.rounds, "expected at least one round"
            assert all(
                r.draft_status == DRAFT_STATUS_TIMEOUT for r in res.rounds
            )
            # fallback rounds: no candidates drafted/verified, 1 token each
            assert all(r.drafted_token_ids == [] for r in res.rounds)
            assert all(r.verified_positions == 0 for r in res.rounds)
            assert all(len(r.appended_token_ids) == 1 for r in res.rounds)
            assert res.total_verified_positions == 0
            # target calls counted by actual number: one per fallback round
            assert res.num_target_model_calls == len(res.rounds)
            assert res.num_target_model_calls == len(res.token_ids)
            # draft calls count only on-time candidate positions: none
            assert res.num_draft_model_calls == 0


def test_timed_out_call_is_actively_aborted(models):
    """The draft call must be cancelled, not just ignored."""
    draft, target = models
    events: list[str] = []

    async def slow_runner(prefix, k):
        try:
            await asyncio.sleep(30)  # would hang forever without the abort
            return draft.draft(prefix, k)
        except asyncio.CancelledError:
            events.append("aborted")
            raise

    res = asyncio.run(speculative_decode_async(
        draft, target, [3, 5], 4, 2,
        draft_timeout_s=0.01,
        draft_runner=slow_runner,
    ))
    assert events and all(e == "aborted" for e in events)
    assert len(events) == len(res.rounds)
    assert all(r.draft_status == DRAFT_STATUS_TIMEOUT for r in res.rounds)


def test_late_candidates_are_discarded(models):
    """A draft that finishes after the wait limit contributes nothing.

    The runner below simulates an underlying call that cannot be cancelled:
    it suppresses the abort and still produces candidates, late.  Those
    candidates must be discarded all the same.
    """
    draft, target = models
    prompt = [7, 11]
    would_be_late: list[int] = []

    async def late_runner(prefix, k):
        try:
            await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            pass  # uncancellable underlying work: finishes anyway, late
        cands = draft.draft(prefix, k)
        would_be_late.extend(cands)
        return cands

    res = asyncio.run(speculative_decode_async(
        draft, target, prompt, 16, 4,
        draft_timeout_s=0.01,
        draft_runner=late_runner,
    ))
    assert would_be_late, "the runner did produce (late) candidates"
    # none of them leaked into the trace, the output, or the metrics
    assert all(r.draft_status == DRAFT_STATUS_TIMEOUT for r in res.rounds)
    assert all(r.drafted_token_ids == [] for r in res.rounds)
    assert res.num_draft_model_calls == 0
    ref = greedy_decode(target, prompt, 16)
    assert res.token_ids == ref.token_ids
    assert res.stop_reason == ref.stop_reason


# ---------------------------------------------------------------------------
# 2. Slot bookkeeping: released only after the call actually ends.
# ---------------------------------------------------------------------------

def test_slot_released_only_after_draft_call_ends(models):
    draft, target = models
    sem = asyncio.Semaphore(1)
    events: list[str] = []

    async def slow_cleanup_runner(prefix, k):
        try:
            await asyncio.sleep(30)
            return draft.draft(prefix, k)
        finally:
            # cleanup after the abort takes some time; the slot must still
            # be held while the call is winding down
            await asyncio.sleep(0.05)
            assert sem.locked(), "slot released before the draft call ended"
            events.append("draft-ended")

    res = asyncio.run(speculative_decode_async(
        draft, target, [1, 2], 3, 2,
        draft_timeout_s=0.01,
        draft_semaphore=sem,
        draft_runner=slow_cleanup_runner,
    ))
    assert res.rounds and all(
        r.draft_status == DRAFT_STATUS_TIMEOUT for r in res.rounds
    )
    # every aborted call fully ended (its cleanup ran) ...
    assert events == ["draft-ended"] * len(res.rounds)
    # ... and the slot is free again afterwards
    assert not sem.locked()


def test_slot_recovery_after_timeouts(models):
    """After a decode full of timeouts, the next decode drafts normally."""
    draft, target = models
    sem = asyncio.Semaphore(1)
    prompt = [0]

    slow = asyncio.run(speculative_decode_async(
        draft, target, prompt, 16, 4,
        draft_timeout_s=0.01,
        draft_semaphore=sem,
        draft_latency_s=0.2,
    ))
    assert all(r.draft_status == DRAFT_STATUS_TIMEOUT for r in slow.rounds)
    assert not sem.locked()

    fast = asyncio.run(speculative_decode_async(
        draft, target, prompt, 16, 4,
        draft_timeout_s=1.0,
        draft_semaphore=sem,
    ))
    assert fast.rounds
    assert all(r.draft_status == DRAFT_STATUS_OK for r in fast.rounds)
    # both agree with the greedy reference
    ref = greedy_decode(target, prompt, 16)
    assert slow.token_ids == ref.token_ids == fast.token_ids
    assert slow.stop_reason == ref.stop_reason == fast.stop_reason


# ---------------------------------------------------------------------------
# 3. Concurrency cap: busy slot -> quota_exhausted; free slot -> ok.
# ---------------------------------------------------------------------------

def test_quota_exhausted_and_recovery_under_concurrency(models):
    draft, target = models

    async def scenario():
        sem = asyncio.Semaphore(1)

        async def slow_runner(prefix, k):
            await asyncio.sleep(0.05)
            return draft.draft(prefix, k)

        async def fast_runner(prefix, k):
            return draft.draft(prefix, k)

        # A holds the single slot across (almost) its whole decode
        a = asyncio.create_task(speculative_decode_async(
            draft, target, [0], 16, 4,
            draft_timeout_s=5.0,
            draft_semaphore=sem,
            draft_runner=slow_runner,
        ))
        await asyncio.sleep(0.01)  # let A take the slot
        b = asyncio.create_task(speculative_decode_async(
            draft, target, [0], 16, 4,
            draft_timeout_s=5.0,
            draft_semaphore=sem,
            draft_runner=fast_runner,
        ))
        res_b = await b
        res_a = await a
        # recovery: the slot is free again, drafting works immediately
        res_c = await speculative_decode_async(
            draft, target, [0], 16, 4,
            draft_timeout_s=5.0,
            draft_semaphore=sem,
            draft_runner=fast_runner,
        )
        return res_a, res_b, res_c

    res_a, res_b, res_c = asyncio.run(scenario())
    ref = greedy_decode(target, [0], 16)

    assert res_a.rounds
    assert all(r.draft_status == DRAFT_STATUS_OK for r in res_a.rounds)
    # B never got a slot: every round fell back with the quota reason
    assert res_b.rounds
    assert all(
        r.draft_status == DRAFT_STATUS_QUOTA_EXHAUSTED for r in res_b.rounds
    )
    assert res_b.num_draft_model_calls == 0
    assert res_b.num_target_model_calls == len(res_b.rounds)
    # C after recovery drafts normally again
    assert res_c.rounds
    assert all(r.draft_status == DRAFT_STATUS_OK for r in res_c.rounds)
    # all three outputs are identical to plain greedy decoding
    for res in (res_a, res_b, res_c):
        assert res.token_ids == ref.token_ids
        assert res.stop_reason == ref.stop_reason


def test_zero_slot_semaphore_forces_quota_exhausted(models):
    draft, target = models
    res = asyncio.run(speculative_decode_async(
        draft, target, [2, 4], 8, 4,
        draft_timeout_s=1.0,
        draft_semaphore=asyncio.Semaphore(0),  # no slots at all
    ))
    assert all(
        r.draft_status == DRAFT_STATUS_QUOTA_EXHAUSTED for r in res.rounds
    )
    ref = greedy_decode(target, [2, 4], 8)
    assert res.token_ids == ref.token_ids
    assert res.stop_reason == ref.stop_reason


# ---------------------------------------------------------------------------
# 4. Mixed rounds and metric accounting.
# ---------------------------------------------------------------------------

def test_mixed_ok_and_timeout_rounds(models):
    """Rounds alternate timeout/ok; the round after a timeout drafts again."""
    draft, target = models
    prompt, max_new, gamma = [5, 12, 7], 20, 2
    call_index = 0

    async def alternating_runner(prefix, k):
        nonlocal call_index
        call_index += 1
        if call_index % 2 == 1:
            await asyncio.sleep(0.2)  # odd calls are late
        return draft.draft(prefix, k)

    res = asyncio.run(speculative_decode_async(
        draft, target, prompt, max_new, gamma,
        draft_timeout_s=0.02,
        draft_semaphore=asyncio.Semaphore(1),
        draft_runner=alternating_runner,
    ))
    statuses = [r.draft_status for r in res.rounds]
    assert DRAFT_STATUS_TIMEOUT in statuses
    assert DRAFT_STATUS_OK in statuses
    # a timeout round is followed by a normal drafting round
    first_timeout = statuses.index(DRAFT_STATUS_TIMEOUT)
    assert any(s == DRAFT_STATUS_OK for s in statuses[first_timeout + 1:])

    ref = greedy_decode(target, prompt, max_new)
    assert res.token_ids == ref.token_ids
    assert res.stop_reason == ref.stop_reason

    # metric accounting across mixed rounds
    assert res.num_target_model_calls == len(res.rounds)
    assert res.total_verified_positions == sum(
        r.verified_positions for r in res.rounds
    )
    assert res.num_draft_model_calls == sum(
        len(r.drafted_token_ids) for r in res.rounds
    )
    for r in res.rounds:
        if r.draft_status == DRAFT_STATUS_OK:
            assert r.verified_positions == len(r.drafted_token_ids) >= 1
        else:
            assert r.verified_positions == 0
            assert r.drafted_token_ids == []
    rebuilt = [t for r in res.rounds for t in r.appended_token_ids]
    assert rebuilt == res.token_ids


def test_no_wait_limit_when_timeout_disabled(models):
    draft, target = models
    res = asyncio.run(speculative_decode_async(
        draft, target, [9], 12, 4,
        draft_timeout_s=None,       # wait as long as the draft needs
        draft_latency_s=0.05,
    ))
    assert all(r.draft_status == DRAFT_STATUS_OK for r in res.rounds)
    ref = greedy_decode(target, [9], 12)
    assert res.token_ids == ref.token_ids


def test_fallback_round_stops_at_eos(models):
    """The greedy fallback token can itself be EOS and must stop decoding."""
    draft, target = models
    # find a prompt whose greedy decode ends with EOS within the cap
    prompt = None
    for first in range(VOCAB_SIZE):
        candidate = [first]
        ref = greedy_decode(target, candidate, 64)
        if ref.stop_reason == "eos":
            prompt = candidate
            break
    assert prompt is not None, "no EOS-terminating prompt found"

    res = asyncio.run(speculative_decode_async(
        draft, target, prompt, 64, 4,
        draft_timeout_s=0.01,
        draft_latency_s=0.2,  # force fallback rounds only
    ))
    ref = greedy_decode(target, prompt, 64)
    assert res.stop_reason == "eos" == ref.stop_reason
    assert res.token_ids == ref.token_ids
    assert res.token_ids[-1] == EOS_ID
    assert EOS_ID not in res.token_ids[:-1]


def test_zero_max_new_tokens_async(models):
    draft, target = models
    res = asyncio.run(speculative_decode_async(
        draft, target, [1, 2, 3], 0, 4,
        draft_timeout_s=0.01,
        draft_latency_s=0.2,
    ))
    assert res.token_ids == []
    assert res.rounds == []
    assert res.num_target_model_calls == 0
    assert res.num_draft_model_calls == 0
