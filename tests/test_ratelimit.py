import pytest

from ttcdelay.ratelimit import SlidingWindowLimiter


class Clock:
    def __init__(self):
        self.t = 50.0

    def __call__(self) -> float:
        return self.t


def test_allows_up_to_limit_then_waits():
    clock = Clock()
    limiter = SlidingWindowLimiter(3, now=clock)
    assert [limiter.check("a") for _ in range(3)] == [None, None, None]
    clock.t += 0.5
    assert limiter.check("a") == 60  # ceil(59.5)
    assert limiter.check("b") is None
    clock.t += 59.0
    assert limiter.check("a") == 1  # 0.5 s left: rounded up, never 0
    clock.t += 0.5
    assert limiter.check("a") is None  # the first three left the window


def test_rejected_requests_do_not_extend_the_wait():
    clock = Clock()
    limiter = SlidingWindowLimiter(1, now=clock)
    assert limiter.check("a") is None
    for _ in range(10):
        clock.t += 5
        limiter.check("a")
    clock.t += 10.5
    assert limiter.check("a") is None


def test_rate_limit_forgets_idle_clients():
    clock = Clock()
    limiter = SlidingWindowLimiter(5, now=clock)
    for i in range(100):
        assert limiter.check(f"10.0.0.{i}") is None
    assert len(limiter) == 100
    clock.t += 61
    assert len(limiter) == 0
    limiter.check("new")
    assert len(limiter) == 1


def test_check_evicts_idle_clients_but_keeps_active_ones():
    clock = Clock()
    limiter = SlidingWindowLimiter(5, now=clock)
    limiter.check("old")
    clock.t += 30
    limiter.check("recent")
    clock.t += 31  # "old" idle for 61 s, "recent" for 31 s
    limiter.check("now")
    assert limiter.keys() == ["recent", "now"]


@pytest.mark.parametrize("limit", [0, -1])
def test_rate_limit_disabled_with_zero(limit):
    limiter = SlidingWindowLimiter(limit, now=Clock())
    assert all(limiter.check("a") is None for _ in range(1000))
    assert len(limiter) == 0


def test_concurrent_checks_count_exactly():
    from concurrent.futures import ThreadPoolExecutor

    limiter = SlidingWindowLimiter(50)
    keys = [f"k{i % 7}" for i in range(2000)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(limiter.check, keys))
    assert sum(r is None for r in results) == 7 * 50
