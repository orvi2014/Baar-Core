"""
BudgetLimit: tenant / team / user caps that many runs share, on top of each run's budget.

Backends: in-memory (shared per process), SQLite, fakeredis, and real Redis /
PostgreSQL when BAAR_TEST_REDIS_URL / BAAR_TEST_POSTGRES_URL are set.
"""

import multiprocessing as mp
import time
import uuid
from unittest.mock import patch

import pytest

from baar import BAARRouter, BudgetExhausted, BudgetLimit
from baar.core.budget import BudgetExceeded, BudgetTracker, BudgetWindow
from baar.core.stores import BudgetStore, MemoryBudgetStore, SQLiteBudgetStore
from tests.test_distributed_store import PG_URL, REDIS_URL, TTL, WAIT, make_store
from tests.test_output_overrun import completion_echo, make_router, priced  # noqa: F401  (fixture)


def _name(prefix="user") -> str:
    return f"{prefix}:{uuid.uuid4().hex[:10]}"


# ── BudgetLimit itself ────────────────────────────────────────────────────────

def test_budget_limit_validation():
    with pytest.raises(ValueError):
        BudgetLimit("", 1.0)
    with pytest.raises(ValueError):
        BudgetLimit("user:a", -1.0)
    with pytest.raises(ValueError):
        BudgetLimit("user:a", float("inf"))
    with pytest.raises(ValueError):
        BudgetTracker(1.0, limits=[BudgetLimit("user:a", 1.0), BudgetLimit("user:a", 2.0)])


def test_without_limits_nothing_changes():
    t = BudgetTracker(1.0)
    assert t.binding_scope is None and t.limits_summary() == []
    assert t.summary()["limits"] == []


# ── one tracker ───────────────────────────────────────────────────────────────

def test_limit_blocks_although_the_run_has_budget():
    user = _name()
    t = BudgetTracker(1.0, limits=[BudgetLimit(user, 0.5)])
    assert t.remaining == pytest.approx(0.5)
    assert t.binding_scope == user
    with pytest.raises(BudgetExceeded) as e:
        t.check_and_reserve(0.6)
    assert e.value.scope == user and user in str(e.value)
    assert t.reserved == 0.0
    t.cancel_reservation(t.check_and_reserve(0.5))


def test_run_budget_still_applies():
    t = BudgetTracker(0.2, limits=[BudgetLimit(_name(), 5.0)])
    with pytest.raises(BudgetExceeded) as e:
        t.check_and_reserve(0.3)
    assert e.value.scope is None
    assert t.binding_scope is None


def test_failed_level_releases_the_levels_before_it():
    a, b = _name("tenant"), _name("user")
    t = BudgetTracker(1.0, limits=[BudgetLimit(a, 1.0), BudgetLimit(b, 0.1)])
    with pytest.raises(BudgetExceeded) as e:
        t.check_and_reserve(0.5)
    assert e.value.scope == b
    assert t.reserved == 0.0
    assert [lim["reserved"] for lim in t.limits_summary()] == [0.0, 0.0]


def test_cost_is_charged_to_every_level_and_released_everywhere():
    a, b = _name("tenant"), _name("user")
    t = BudgetTracker(1.0, limits=[BudgetLimit(a, 2.0), BudgetLimit(b, 0.8)])
    r = t.check_and_reserve(0.3)
    assert [lim["reserved"] for lim in t.limits_summary()] == [pytest.approx(0.3)] * 2
    t._charge(0.25)
    t.cancel_reservation(r)
    lims = {lim["name"]: lim for lim in t.limits_summary()}
    assert t.spent == pytest.approx(0.25)
    assert lims[a]["spent"] == pytest.approx(0.25) and lims[a]["remaining"] == pytest.approx(1.75)
    assert lims[b]["spent"] == pytest.approx(0.25) and lims[b]["reserved"] == 0.0
    assert t.utilization == pytest.approx(0.25 / 0.8)    # the most-used level


def test_settle_charges_every_level():
    user = _name()
    t = BudgetTracker(1.0, limits=[BudgetLimit(user, 1.0)])
    t.settle_reservation(t.check_and_reserve(0.4))
    assert t.spent == pytest.approx(0.4)
    assert t.limits_summary()[0]["spent"] == pytest.approx(0.4)


def test_extend_checks_every_level():
    user = _name()
    t = BudgetTracker(1.0, limits=[BudgetLimit(user, 0.5)])
    r = t.check_and_reserve(0.3)
    t.extend_reservation(r, 0.1)
    assert r.amount == pytest.approx(0.4) and t.limits_summary()[0]["reserved"] == pytest.approx(0.4)
    with pytest.raises(BudgetExceeded) as e:
        t.extend_reservation(r, 0.2)
    assert e.value.scope == user
    t.cancel_reservation(r)
    assert t.reserved == 0.0 and t.limits_summary()[0]["reserved"] == 0.0


def test_record_manual_charges_limits():
    user = _name()
    t = BudgetTracker(1.0, limits=[BudgetLimit(user, 1.0)])
    with patch("baar.core.budget.cost_per_token", return_value=(0.01, 0.02)):
        rec = t.record_manual("m", 100, 10)
    assert rec.cost == pytest.approx(0.03)
    assert t.limits_summary()[0]["spent"] == pytest.approx(0.03)


def test_limit_with_its_own_store(tmp_path):
    shared = SQLiteBudgetStore(str(tmp_path / "limits.db"), namespace="org")
    t = BudgetTracker(1.0, limits=[BudgetLimit("org", 0.3, store=shared)])
    with pytest.raises(BudgetExceeded):
        t.check_and_reserve(0.4)
    t.settle_reservation(t.check_and_reserve(0.2))
    assert shared.get_spent() == pytest.approx(0.2)


def test_store_without_for_namespace_needs_an_explicit_limit_store():
    class Custom(MemoryBudgetStore):
        for_namespace = None
    with pytest.raises(TypeError):
        BudgetTracker(1.0, store=Custom(), limits=[BudgetLimit("user:x", 1.0)])

    class Plain(BudgetStore):
        pass
    with pytest.raises(TypeError):
        BudgetTracker(1.0, store=Plain(), limits=[BudgetLimit("user:x", 1.0)])


# ── many runs, one limit ──────────────────────────────────────────────────────

def test_in_memory_limit_is_shared_by_routers_in_the_process():
    user = _name()
    t1 = BudgetTracker(1.0, limits=[BudgetLimit(user, 0.5)])
    t2 = BudgetTracker(1.0, limits=[BudgetLimit(user, 0.5)])
    r1 = t1.check_and_reserve(0.3)
    with pytest.raises(BudgetExceeded) as e:
        t2.check_and_reserve(0.3)
    assert e.value.scope == user
    t1.settle_reservation(r1)
    assert t2.remaining == pytest.approx(0.2)
    assert t2.spent == 0.0                     # each run keeps its own spend


@pytest.mark.parametrize("kind", ["sqlite", "fakeredis", "redis", "postgres"])
def test_limit_is_shared_by_runs_on_a_backend(kind, tmp_path):
    base = make_store(kind, tmp_path)
    tenant, user = _name("tenant"), _name("user")
    limits = [BudgetLimit(tenant, 1.0), BudgetLimit(user, 0.5)]
    t1 = BudgetTracker(1.0, store=base.for_namespace(_name("run")), limits=limits, lease_ttl=60)
    t2 = BudgetTracker(1.0, store=base.for_namespace(_name("run")), limits=limits, lease_ttl=60)
    t1.settle_reservation(t1.check_and_reserve(0.3))
    with pytest.raises(BudgetExceeded) as e:
        t2.check_and_reserve(0.3)
    assert e.value.scope == user
    t2.settle_reservation(t2.check_and_reserve(0.2))
    lims = {lim["name"]: lim for lim in t1.limits_summary()}
    assert lims[user]["spent"] == pytest.approx(0.5)
    assert lims[tenant]["spent"] == pytest.approx(0.5)
    assert t1.spent == pytest.approx(0.3) and t2.spent == pytest.approx(0.2)


@pytest.mark.parametrize("kind", ["sqlite", "fakeredis"])
def test_expired_limit_lease_frees_the_limit(kind, tmp_path):
    """A worker that dies mid-call does not hold the shared limit forever."""
    base = make_store(kind, tmp_path)
    user = _name()
    t1 = BudgetTracker(1.0, store=base.for_namespace(_name("run")), limits=[BudgetLimit(user, 0.5)], lease_ttl=TTL)
    t2 = BudgetTracker(1.0, store=base.for_namespace(_name("run")), limits=[BudgetLimit(user, 0.5)], lease_ttl=60)
    t1.check_and_reserve(0.4)                  # never released
    with pytest.raises(BudgetExceeded):
        t2.check_and_reserve(0.4)
    time.sleep(WAIT)
    t2.cancel_reservation(t2.check_and_reserve(0.4))


def test_renew_keeps_limit_leases_alive(tmp_path):
    base = make_store("sqlite", tmp_path)
    user = _name()
    t = BudgetTracker(1.0, store=base.for_namespace(_name("run")), limits=[BudgetLimit(user, 1.0)], lease_ttl=TTL)
    r = t.check_and_reserve(0.4)
    for _ in range(3):
        time.sleep(TTL / 2)
        t.renew_reservation(r, force=True)
    assert t.limits_summary()[0]["reserved"] == pytest.approx(0.4)
    time.sleep(WAIT)
    assert t.limits_summary()[0]["reserved"] == 0.0
    t.renew_reservation(r, force=True)         # expired: taken again
    assert t.limits_summary()[0]["reserved"] == pytest.approx(0.4)
    t.cancel_reservation(r)


def test_limit_windows_are_separate_per_limit():
    user, tenant = _name(), _name("tenant")
    t = BudgetTracker(1.0, limits=[
        BudgetLimit(user, 0.5, window=BudgetWindow.DAILY),
        BudgetLimit(tenant, 5.0, window=BudgetWindow.MONTHLY),
    ])
    t.settle_reservation(t.check_and_reserve(0.2))
    user_store = t._levels[1].store._get_store()
    tenant_store = t._levels[2].store._get_store()
    assert user_store._namespace.startswith(user + ":20") and len(user_store._namespace) == len(user) + 11
    assert tenant_store._namespace.startswith(tenant + ":20") and len(tenant_store._namespace) == len(tenant) + 8
    # Another router in the process sees the same day's spend.
    t2 = BudgetTracker(1.0, limits=[BudgetLimit(user, 0.5, window=BudgetWindow.DAILY)])
    assert t2.remaining == pytest.approx(0.3)


# ── across processes ──────────────────────────────────────────────────────────

def _limit_worker(spec, tenant, run_ns, tries, queue):
    from tests.test_distributed_store import _store_from_spec
    kind, arg, _ = spec
    store = _store_from_spec((kind, arg, run_ns))
    t = BudgetTracker(1.0, store=store, limits=[BudgetLimit(tenant, 1.0)], lease_ttl=60)
    got = 0
    for _ in range(tries):
        try:
            r = t.check_and_reserve(0.1)
        except BudgetExceeded:
            continue
        t._charge(0.1)
        t.cancel_reservation(r)
        got += 1
    queue.put(got)


@pytest.mark.parametrize("kind", ["sqlite", "redis", "postgres"])
def test_many_processes_never_overspend_a_shared_limit(kind, tmp_path):
    if kind == "sqlite":
        spec = ("sqlite", str(tmp_path / "shared.db"), None)
    else:
        url = REDIS_URL if kind == "redis" else PG_URL
        if not url:
            pytest.skip(f"no {kind} server configured")
        spec = (kind, url, None)
    tenant = _name("tenant")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_limit_worker, args=(spec, tenant, _name("run"), 6, queue)) for _ in range(6)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    granted = sum(queue.get(timeout=10) for _ in procs)
    assert granted == 10                       # each run could afford 6; the tenant only 10 in total
    from tests.test_distributed_store import _store_from_spec
    limit_store = _store_from_spec((spec[0], spec[1], tenant))
    assert limit_store.get_spent() == pytest.approx(1.0)
    assert limit_store.get_reserved() == 0.0


# ── router ────────────────────────────────────────────────────────────────────

def test_router_refuses_when_a_limit_runs_out(priced):
    user = _name()
    router = make_router(budget=1.0, limits=[BudgetLimit(user, 0.0)])
    with patch("baar.router.litellm.completion", side_effect=completion_echo()) as call:
        with pytest.raises(BudgetExhausted) as e:
            router.chat("hello")
    assert call.call_count == 0
    assert e.value.scope == user
    assert f'limit "{user}" reached' in str(e.value)


def test_router_reservation_refused_by_a_limit_names_it(priced):
    user = _name()
    router = make_router(budget=1.0, limits=[BudgetLimit(user, 1.0)])
    with patch.object(router._tracker, "check_and_reserve",
                      side_effect=BudgetExceeded(0.1, 0.0, "(reservation)", scope=user)):
        with pytest.raises(BudgetExhausted) as e:
            router._reserve(0.1)
    assert e.value.scope == user


def test_router_charges_limits_and_reports_them(priced):
    user, tenant = _name(), _name("tenant")
    router = make_router(budget=1.0, limits=[BudgetLimit(tenant, 10.0), BudgetLimit(user, 2.0)])
    with patch("baar.router.litellm.completion", side_effect=completion_echo()):
        router.chat("hello")
    cost = router.log.steps[-1].cost
    s = router.budget_summary()
    assert s["spent"] == pytest.approx(cost) and s["reserved"] == 0.0 and router.reserved == 0.0
    assert s["binding_limit"] is None
    assert {lim["name"]: lim["spent"] for lim in s["limits"]} == {
        tenant: pytest.approx(cost), user: pytest.approx(cost)}
    assert s["remaining"] == pytest.approx(1.0 - cost)


def test_router_remaining_follows_the_tightest_limit(priced):
    user = _name()
    router = make_router(budget=1.0, limits=[BudgetLimit(user, 0.05)])
    assert router.remaining == pytest.approx(0.05)
    assert router.budget_summary()["binding_limit"] == user
    assert isinstance(router, BAARRouter)


def test_zero_limit_is_fully_used_and_windowed_run_store_still_derives_limits(tmp_path):
    user = _name()
    base = SQLiteBudgetStore(str(tmp_path / "w.db"), namespace=_name("run"))
    t = BudgetTracker(1.0, store=base, window=BudgetWindow.DAILY, limits=[BudgetLimit(user, 0.0)])
    assert t.utilization == 1.0 and t.remaining == 0.0
    assert t._levels[1].store._namespace == user      # the limit is not split by the run's window
    with pytest.raises(BudgetExceeded):
        t.check_and_reserve(0.01)
