"""Greedy speculative decoding on top of the fixed-weight n-gram models.

Algorithm (per round):

1. The draft model autoregressively proposes up to ``gamma`` candidate
   tokens (``gamma`` = max positions verified per round, capped by the
   remaining generation budget; drafting stops early if EOS is drafted).
2. The target model verifies all candidate positions with ONE batched
   NumPy call, seeing only the confirmed prefix and earlier candidates.
3. The longest matching prefix of candidates is accepted.  On the first
   mismatch the target model's prediction at that position is appended and
   the remaining candidates are discarded; if every candidate matches, the
   target's next prediction rides along as a free "bonus" token.
4. The next round continues from the confirmed sequence.  Decoding stops
   at EOS or when the generation-length cap is reached.

Because every emitted token is the target model's greedy prediction given
the tokens before it, the output is identical to plain greedy decoding
with the target model (verified by the test-suite).

Slow-draft fallback (``speculative_decode_async``)
--------------------------------------------------

The async variant additionally bounds how long a round may wait for the
draft model and how many draft calls may run concurrently per process:

* Each round first tries to take one draft slot from a process-wide
  semaphore (non-blocking).  No free slot -> the round is traced as
  ``quota_exhausted``.
* With a slot, the draft call is awaited for at most ``draft_timeout_s``.
  A call that overruns is actively cancelled (asyncio cancellation); the
  round is traced as ``timeout`` and any late candidates are discarded.
  The slot is handed back only after the draft call has actually ended
  (cancellation included), never earlier.
* A round that skips drafting lets the target model greedily append ONE
  token from the confirmed prefix instead, so decoding always progresses
  and the output still matches token-by-token greedy decoding.  The next
  round tries to draft again as usual.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Sequence

from .models import EOS_ID, DraftModel, TargetModel

log = logging.getLogger(__name__)

STOP_EOS = "eos"
STOP_MAX_NEW_TOKENS = "max_new_tokens"

# Why a round did (not) use drafted candidates.
DRAFT_STATUS_OK = "ok"                        # candidates returned on time
DRAFT_STATUS_TIMEOUT = "timeout"              # wait limit hit, call aborted
DRAFT_STATUS_QUOTA_EXHAUSTED = "quota_exhausted"  # no free draft slot

# A draft attempt: (confirmed prefix, max candidates) -> future candidates.
DraftRunner = Callable[[Sequence[int], int], Awaitable[list[int]]]


@dataclass
class RoundTrace:
    round_index: int
    drafted_token_ids: list[int]
    num_accepted: int            # drafted tokens that matched the target
    appended_token_ids: list[int]  # accepted + correction/bonus (EOS-truncated)
    verified_positions: int      # candidate positions checked this round
    draft_status: str = DRAFT_STATUS_OK  # why drafting was skipped, if it was


@dataclass
class DecodeResult:
    token_ids: list[int]
    stop_reason: str
    num_target_model_calls: int
    total_verified_positions: int
    num_draft_model_calls: int
    rounds: list[RoundTrace] = field(default_factory=list)


def _validate(prompt: Sequence[int], vocab_size: int) -> None:
    for tok in prompt:
        if not 0 <= int(tok) < vocab_size:
            raise ValueError(f"prompt token id {tok} out of range [0, {vocab_size})")


async def _bounded_draft(
    runner: DraftRunner,
    seq: Sequence[int],
    k: int,
    timeout_s: float | None,
) -> tuple[str, list[int]]:
    """Run one draft call under a wait limit.

    Returns ``(draft_status, candidates)``.  When the call overruns
    ``timeout_s`` it is actively cancelled and awaited to its actual end
    (cleanup included); whatever it may still produce afterwards is
    discarded -- late candidates never leak into the output.  Consequently,
    when this coroutine returns (or raises), the draft call is really over.
    """
    task = asyncio.ensure_future(runner(seq, k))
    try:
        if timeout_s is None:
            return DRAFT_STATUS_OK, list(await task)
        done, _pending = await asyncio.wait({task}, timeout=timeout_s)
        if done:
            return DRAFT_STATUS_OK, list(task.result())
        # over the limit: abort the call and wait until it actually ends
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("draft call raised while being aborted")
        return DRAFT_STATUS_TIMEOUT, []
    finally:
        if not task.done():
            # we are being torn down (e.g. client disconnect): do not let
            # the draft call outlive us -- cancel it and wait for the end
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                log.exception("draft call raised during shutdown cleanup")


def _verify_round(
    target: TargetModel,
    seq: Sequence[int],
    generated_so_far: int,
    candidates: Sequence[int],
    max_new_tokens: int,
) -> tuple[int, list[int]]:
    """Verify ``candidates`` with ONE batched target call.

    Returns ``(num_accepted, appended)`` where ``appended`` is the accepted
    prefix plus the target model's correction/bonus token (not yet
    EOS-truncated and not yet applied to any sequence).
    """
    preds = target.batch_next(seq, candidates)
    num_accepted = 0
    for i, cand in enumerate(candidates):
        if int(preds[i]) == cand:
            num_accepted += 1
        else:
            break
    appended = list(candidates[:num_accepted])
    # correction on mismatch, or bonus token when everything matched;
    # only appended if the length cap still leaves room
    if generated_so_far + num_accepted < max_new_tokens:
        appended.append(int(preds[num_accepted]))
    return num_accepted, appended


def speculative_decode(
    draft: DraftModel,
    target: TargetModel,
    prompt_token_ids: Sequence[int],
    max_new_tokens: int,
    max_positions_per_round: int,
) -> DecodeResult:
    """Run greedy speculative decoding; output matches target-model greedy."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if max_positions_per_round < 1:
        raise ValueError("max_positions_per_round must be >= 1")
    _validate(prompt_token_ids, vocab_size=EOS_ID + 1)

    seq = list(prompt_token_ids)      # confirmed sequence (prompt + accepted)
    generated: list[int] = []
    rounds: list[RoundTrace] = []
    num_target_calls = 0
    num_draft_calls = 0
    total_verified = 0
    stop_reason = STOP_MAX_NEW_TOKENS

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        k = min(max_positions_per_round, remaining)

        # 1) draft proposes candidates (autoregressive, stops early on EOS)
        candidates = draft.draft(seq, k)
        num_draft_calls += len(candidates)

        # 2) target verifies all candidate positions in one batched call
        # 3) accept the longest matching prefix of candidates
        num_accepted, appended = _verify_round(
            target, seq, len(generated), candidates, max_new_tokens
        )
        num_target_calls += 1
        total_verified += len(candidates)

        # stop at the first EOS: anything drafted past it is discarded
        if EOS_ID in appended:
            appended = appended[: appended.index(EOS_ID) + 1]
            stop_reason = STOP_EOS

        generated.extend(appended)
        seq.extend(appended)
        rounds.append(
            RoundTrace(
                round_index=len(rounds),
                drafted_token_ids=list(candidates),
                num_accepted=num_accepted,
                appended_token_ids=list(appended),
                verified_positions=len(candidates),
                draft_status=DRAFT_STATUS_OK,
            )
        )
        if stop_reason == STOP_EOS:
            break

    return DecodeResult(
        token_ids=generated,
        stop_reason=stop_reason,
        num_target_model_calls=num_target_calls,
        total_verified_positions=total_verified,
        num_draft_model_calls=num_draft_calls,
        rounds=rounds,
    )


async def speculative_decode_async(
    draft: DraftModel,
    target: TargetModel,
    prompt_token_ids: Sequence[int],
    max_new_tokens: int,
    max_positions_per_round: int,
    *,
    draft_timeout_s: float | None,
    draft_semaphore: asyncio.Semaphore | None = None,
    draft_latency_s: float = 0.0,
    draft_runner: DraftRunner | None = None,
) -> DecodeResult:
    """Speculative decoding that never stalls on a slow/busy draft model.

    Per round:

    * no free draft slot -> trace ``quota_exhausted``;
    * draft not finished within ``draft_timeout_s`` -> the call is
      cancelled, late candidates are discarded, trace ``timeout``;
    * otherwise the on-time candidates are verified as usual (``ok``).

    Rounds that skip drafting append ONE greedy target token from the
    confirmed prefix, so the output is identical to plain greedy decoding
    (same tokens, same stop reason) no matter how the draft model behaves.

    ``draft_timeout_s=None`` disables the wait limit.  ``draft_semaphore``
    is the process-wide pool of draft slots; ``None`` means unlimited.
    ``draft_latency_s`` injects artificial latency into every draft call
    (testing/demo aid).  ``draft_runner`` overrides the draft call itself
    (test seam); the default runner applies the latency and queries the
    draft model.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if max_positions_per_round < 1:
        raise ValueError("max_positions_per_round must be >= 1")
    if draft_timeout_s is not None and draft_timeout_s <= 0:
        raise ValueError("draft_timeout_s must be > 0")
    if draft_latency_s < 0:
        raise ValueError("draft_latency_s must be >= 0")
    _validate(prompt_token_ids, vocab_size=EOS_ID + 1)

    if draft_runner is None:
        async def draft_runner(prefix: Sequence[int], k: int) -> list[int]:
            if draft_latency_s > 0:
                await asyncio.sleep(draft_latency_s)
            return draft.draft(prefix, k)

    seq = list(prompt_token_ids)      # confirmed sequence (prompt + accepted)
    generated: list[int] = []
    rounds: list[RoundTrace] = []
    num_target_calls = 0
    num_draft_calls = 0
    total_verified = 0
    stop_reason = STOP_MAX_NEW_TOKENS

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        k = min(max_positions_per_round, remaining)

        # 1) try to spend one draft slot on this round.  The locked() check
        #    and the acquire() below run without an intervening suspension
        #    point (acquire() on an unlocked semaphore does not yield), so
        #    the take is atomic with respect to other coroutines.
        acquired = draft_semaphore is None or not draft_semaphore.locked()
        if acquired and draft_semaphore is not None:
            await draft_semaphore.acquire()

        # 2) draft with a wait limit; a call that overruns is cancelled.
        draft_status = DRAFT_STATUS_OK
        candidates: list[int] = []
        if not acquired:
            draft_status = DRAFT_STATUS_QUOTA_EXHAUSTED
        else:
            try:
                # _bounded_draft only returns once the draft call is really
                # over, so the slot is never handed back early
                draft_status, candidates = await _bounded_draft(
                    draft_runner, seq, k, draft_timeout_s
                )
            finally:
                if draft_semaphore is not None:
                    # released only after the draft call actually ended
                    draft_semaphore.release()

        if draft_status == DRAFT_STATUS_OK:
            # 3) on-time candidates: verify the block in one batched call
            num_draft_calls += len(candidates)
            num_accepted, appended = _verify_round(
                target, seq, len(generated), candidates, max_new_tokens
            )
            num_target_calls += 1
            total_verified += len(candidates)
            verified_positions = len(candidates)
        else:
            # 3') draft skipped: the target model greedily extends the
            # confirmed prefix by exactly one token (same as greedy-decode)
            num_accepted = 0
            appended = [target.next_token(seq)]
            num_target_calls += 1
            verified_positions = 0

        # stop at the first EOS: anything past it is discarded
        if EOS_ID in appended:
            appended = appended[: appended.index(EOS_ID) + 1]
            stop_reason = STOP_EOS

        generated.extend(appended)
        seq.extend(appended)
        rounds.append(
            RoundTrace(
                round_index=len(rounds),
                drafted_token_ids=(
                    list(candidates) if draft_status == DRAFT_STATUS_OK else []
                ),
                num_accepted=num_accepted,
                appended_token_ids=list(appended),
                verified_positions=verified_positions,
                draft_status=draft_status,
            )
        )
        if stop_reason == STOP_EOS:
            break

    return DecodeResult(
        token_ids=generated,
        stop_reason=stop_reason,
        num_target_model_calls=num_target_calls,
        total_verified_positions=total_verified,
        num_draft_model_calls=num_draft_calls,
        rounds=rounds,
    )


def greedy_decode(
    target: TargetModel,
    prompt_token_ids: Sequence[int],
    max_new_tokens: int,
) -> DecodeResult:
    """Reference decoder: plain token-by-token greedy with the target model."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    _validate(prompt_token_ids, vocab_size=EOS_ID + 1)

    seq = list(prompt_token_ids)
    generated: list[int] = []
    num_target_calls = 0
    stop_reason = STOP_MAX_NEW_TOKENS
    while len(generated) < max_new_tokens:
        tok = target.next_token(seq)
        num_target_calls += 1
        seq.append(tok)
        generated.append(tok)
        if tok == EOS_ID:
            stop_reason = STOP_EOS
            break
    return DecodeResult(
        token_ids=generated,
        stop_reason=stop_reason,
        num_target_model_calls=num_target_calls,
        total_verified_positions=num_target_calls,  # one position per call
        num_draft_model_calls=0,
        rounds=[],
    )
