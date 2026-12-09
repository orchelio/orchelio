"""Runtime monitor: circuit breaker, observed-speed blending, reload penalty, parallel decision."""

from orchelio_core import utility
from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon.backend import FakeBackend
from orchelio_daemon.monitor import DEFAULT_RELOAD_S, Monitor

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
]
SPEED = {"org/Big": {"sec_per_in_token": 0.015, "sec_per_out_token": 0.177, "cold_load_ms": 3000.0},
         "org/Mid": {"sec_per_in_token": 0.0035, "sec_per_out_token": 0.048}}


def pool() -> Pool:
    return Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, speed_by_name=SPEED)


class TestCircuitBreaker:
    def test_trips_after_threshold_and_recovers(self):
        m = Monitor(cooldown_s=60, failure_threshold=2)
        m.observe("Big", ok=False, error="oom")
        assert not m.is_excluded("Big")
        m.observe("Big", ok=False, error="oom")
        assert m.is_excluded("Big") and m.excluded() == {"Big"}
        m.health["Big"].excluded_until = 0.0        # cool-down elapsed
        assert not m.is_excluded("Big")
        m.observe("Big", ok=False)
        m.observe("Big", ok=True, ms=100, completion_tokens=10)   # a success resets the streak
        m.observe("Big", ok=False)
        assert not m.is_excluded("Big") and m.health["Big"].n_fail == 4 and m.health["Big"].n_ok == 1


class TestRateLimitExclusion:
    """A commercial API that rate-limits us tells us how long to wait, which is better information
    than our own fixed cooldown — the model is not broken, it is busy until a stated time."""

    def test_one_rate_limit_excludes_at_once_for_the_vendors_wait(self):
        m = Monitor(cooldown_s=120, failure_threshold=2)
        m.observe("Big", ok=False, error="rate_limited: xai HTTP 429", retry_after_s=45.0)
        # no need to fail twice to learn what we were just told
        assert m.is_excluded("Big")
        left = m.excluded_detail()["Big"]["seconds_left"]
        assert 44.0 < left <= 45.0            # the vendor's 45 s, not the 120 s cooldown
        assert m.excluded_detail()["Big"]["last_error"].startswith("rate_limited")

    def test_a_longer_exclusion_is_not_shortened_by_a_later_shorter_one(self):
        m = Monitor(cooldown_s=120, failure_threshold=2)
        m.observe("Big", ok=False, error="rate_limited", retry_after_s=90.0)
        m.observe("Big", ok=False, error="rate_limited", retry_after_s=5.0)
        assert m.excluded_detail()["Big"]["seconds_left"] > 80.0

    def test_a_failure_without_a_wait_still_needs_the_threshold(self):
        """Only a stated wait short-circuits the threshold; an ordinary failure behaves as before."""
        m = Monitor(cooldown_s=60, failure_threshold=2)
        m.observe("Big", ok=False, error="unavailable: connection refused")
        assert not m.is_excluded("Big")
        m.observe("Big", ok=False, error="unavailable: connection refused")
        assert m.is_excluded("Big")
        assert m.excluded_detail()["Big"]["failures"] == 2

    def test_a_success_clears_the_exclusion(self):
        m = Monitor(cooldown_s=120, failure_threshold=2)
        m.observe("Big", ok=False, error="rate_limited", retry_after_s=30.0)
        m.observe("Big", ok=True, ms=100, completion_tokens=10)
        assert not m.is_excluded("Big") and m.excluded_detail() == {}


class TestSpeedCorrection:
    def test_ewma_blends_observed_rates(self):
        m = Monitor(alpha=0.5)
        m.observe("Mid", ok=True, ms=1000, prompt_tokens=100, completion_tokens=100,
                  prefill_ms=200, decode_ms=800)
        h = m.health["Mid"]
        assert h.ewma_sec_per_in_token == 0.002 and h.ewma_sec_per_out_token == 0.008
        m.observe("Mid", ok=True, ms=1000, prompt_tokens=100, completion_tokens=100,
                  prefill_ms=400, decode_ms=1600)
        assert abs(h.ewma_sec_per_in_token - 0.003) < 1e-9 and abs(h.ewma_sec_per_out_token - 0.012) < 1e-9
        adj = m.adjusted_speed(pool())
        assert adj["org/Mid"]["sec_per_out_token"] == h.ewma_sec_per_out_token
        assert adj["org/Big"]["sec_per_out_token"] == 0.177      # untouched: no observations

    def test_first_observation_blends_into_the_table_value(self):
        # on real hardware a 2-token answer makes qwen3:8b look twice as fast as calibrated, so the
        # EWMA starts from the calibrated rate and short answers are ignored
        m = Monitor(alpha=0.3)
        m.observe("Big", ok=True, ms=200, prompt_tokens=20, completion_tokens=2, decode_ms=200,
                  base_rates=SPEED["org/Big"])
        assert m.health["Big"].ewma_sec_per_out_token is None          # 2 tokens: ignored
        m.observe("Big", ok=True, ms=2000, prompt_tokens=20, completion_tokens=20, decode_ms=2000,
                  prefill_ms=100, base_rates=SPEED["org/Big"])
        h = m.health["Big"]
        assert abs(h.ewma_sec_per_out_token - (0.7 * 0.177 + 0.3 * 0.1)) < 1e-9
        assert abs(h.ewma_sec_per_in_token - (0.7 * 0.015 + 0.3 * 0.005)) < 1e-9

    def test_wall_time_falls_back_to_decode(self):
        m = Monitor()
        m.observe("Mid", ok=True, ms=500, completion_tokens=50)
        assert m.health["Mid"].ewma_sec_per_out_token == 0.01

    def test_reload_penalty_only_for_models_not_loaded(self):
        m = Monitor()
        m.refresh_loaded(FakeBackend({"big": "x", "mid": "y"}, loaded=["mid"]), force=True)
        adj = m.adjusted_speed(pool())
        assert adj["org/Mid"]["reload_s"] == 0.0 and adj["org/Big"]["reload_s"] == 3.0   # from cold_load_ms
        # the core's time estimate includes the penalty; the measured table (no reload_s) is unchanged
        assert utility.model_time_sec(10, 10, adj["org/Big"]) == 10 * 0.015 + 10 * 0.177 + 3.0
        assert utility.model_time_sec(10, 10, SPEED["org/Big"]) == 10 * 0.015 + 10 * 0.177
        m2 = Monitor()
        m2.refresh_loaded(FakeBackend({"big": "x", "mid": "y"}, loaded=["big"]), force=True)
        assert m2.adjusted_speed(pool())["org/Mid"]["reload_s"] == DEFAULT_RELOAD_S

    def test_no_penalty_when_nothing_is_known_to_be_loaded(self):
        m = Monitor()
        adj = m.adjusted_speed(pool())
        assert all(v["reload_s"] == 0.0 for v in adj.values())


class TestParallelDecision:
    def test_env(self):
        assert not Monitor.parallel_ok({})
        assert not Monitor.parallel_ok({"OLLAMA_NUM_PARALLEL": "1"})
        assert Monitor.parallel_ok({"OLLAMA_NUM_PARALLEL": "4"})
        assert not Monitor.parallel_ok({"OLLAMA_NUM_PARALLEL": "many"})
