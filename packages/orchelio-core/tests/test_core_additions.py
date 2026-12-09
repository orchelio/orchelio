"""Tests for the text side: message → prompt view, the light pool, the cost and time estimates."""

import pytest

from orchelio_core.pool import Pool, load_pool, model_meta_from_list, safe_mid
from orchelio_core.prompts import classification_text, last_user_text, messages_to_prompt
from orchelio_core.utility import DATASET_FORMAT

MODEL_LIST = [
    {"family": "oss", "name": "org/Big", "alias": "big", "reason_effort": "",
     "cost_input": 0.08, "cost_output": 0.40},
    {"family": "oss", "name": "org/Mid", "alias": "mid", "reason_effort": "",
     "cost_input": 0.017, "cost_output": 0.085, "max_wq": 0.5},
]



class TestFormatIgnoresAToolsSystemPrompt:
    """A coding assistant (Continue, Cline) sends its own system prompt on every request. Its words
    match the code patterns, so every request through the tool would come out `code` — a question
    about a temple included. The code patterns see the latest user turn only; the
    multiple-choice and classification patterns still see the whole prompt, because an instruction
    prefix is exactly where a caller states the shape of the answer it wants."""

    CONTINUE = ("You are an expert software developer. You give helpful and concise responses. "
                "When asked to write code, output a single code block in markdown.")

    def fmt(self, messages):
        from orchelio_core.format import infer_format
        from orchelio_core.prompts import last_user_text, messages_to_prompt
        return infer_format(messages_to_prompt(messages), code_text=last_user_text(messages))

    def test_a_tools_preamble_does_not_decide_the_format(self):
        msgs = [{"role": "system", "content": self.CONTINUE},
                {"role": "user", "content": "法隆寺はどこにある？"}]
        assert self.fmt(msgs) == "gen"
        # the same words in the user turn still mean code
        msgs[1]["content"] = "write a Python function that reverses a string"
        assert self.fmt(msgs) == "code"

    def test_a_code_block_earlier_in_the_chat_does_not_decide_later_turns(self):
        """Once the model has answered with a code block, that block stays in the history; it must not
        make every later turn of the same chat come out `code` ("1233+432は？" included)."""
        answer = "```python\ndef add(a, b):\n    return a + b\n```"
        convo = [{"role": "system", "content": self.CONTINUE},
                 {"role": "user", "content": "pythonで簡単な関数つくって"},
                 {"role": "assistant", "content": answer},
                 {"role": "user", "content": "1233+432は？"}]
        assert self.fmt(convo) == "gen"
        convo += [{"role": "assistant", "content": "1665 です。"},
                  {"role": "user", "content": "簡単な微分の問題つくって"}]
        assert self.fmt(convo) == "gen"
        convo += [{"role": "assistant", "content": "f(x) = 3x^2 + 2x + 5"},
                  {"role": "user", "content": "write a function that reverses a string"}]
        assert self.fmt(convo) == "code"      # the latest turn asks for code

    def test_the_other_formats_still_read_the_instruction(self):
        assert self.fmt([{"role": "system", "content": 'Respond with only "yes" or "no".'},
                         {"role": "user", "content": "Is this positive? The battery died."}]) == "cls"
        mc = [{"role": "user", "content": "Options: {A, B}\nWhich?\nA. 1\nB. 2\n\nAnswer:"}]
        assert self.fmt(mc) == "mc"

    def test_the_evaluation_prompts_are_unchanged(self):
        """The measured statistics are keyed by these formats, so the four evaluation shapes must come
        out as before (the code one from the `def` in the body, not from the system prompt)."""
        from orchelio_core.format import infer_format
        from orchelio_core.prompts import (
            SYSTEM_PROMPT_CLS_MRPC,
            SYSTEM_PROMPT_GEN_MATH,
            code_prompt,
            mc_prompt,
            plain_prompt,
        )
        assert infer_format(mc_prompt("Which planet?", ["Mars", "Jupiter"])) == "mc"
        assert infer_format(plain_prompt("A man plays guitar. A person plays music.",
                                         SYSTEM_PROMPT_CLS_MRPC)) == "cls"
        assert infer_format(plain_prompt("Natalia sold 48 clips. How many?", SYSTEM_PROMPT_GEN_MATH)) == "gen"
        assert infer_format(code_prompt("def has_close(numbers, t):\n    pass",
                                        "assert has_close([1.0], 0.5) is False")) == "code"

class TestPrompts:
    def test_messages_to_prompt_system_first(self):
        msgs = [{"role": "user", "content": "hi"}, {"role": "system", "content": "be terse"},
                {"role": "assistant", "content": "hello"}, {"role": "user", "content": "2+2?"}]
        assert messages_to_prompt(msgs) == "be terse\n\nhi\n\nhello\n\n2+2?"
        assert last_user_text(msgs) == "2+2?"
        assert last_user_text([{"role": "system", "content": "x"}]) == ""

    def test_classification_text_is_the_latest_user_turn(self):
        """Not the system prompt and not the history either: a chat that begins with the Edo period
        must not have every later arithmetic turn classified as GENERAL, which is what reading the
        text from the start of the conversation up to the cap would do."""
        msgs = [{"role": "system", "content": "Answer Yes or No."},
                {"role": "user", "content": "The cat sat."}]
        assert classification_text(msgs) == "The cat sat."
        assert classification_text([{"role": "system", "content": "only system"}]) == "only system"
        long = [{"role": "user", "content": "x" * 5000}]
        assert len(classification_text(long)) == 2000
        chat = [{"role": "user", "content": "江戸時代の前は？"},
                {"role": "assistant", "content": "安土桃山時代です。" * 300},
                {"role": "user", "content": "324+5346"}]
        assert classification_text(chat) == "324+5346"


class TestPoolLoaders:
    def test_model_meta_from_list(self):
        meta = model_meta_from_list(MODEL_LIST)
        assert set(meta) == {"Big", "Mid"}
        assert meta["Big"]["alias"] == "big" and meta["Big"]["max_wq"] is None
        assert meta["Mid"]["max_wq"] == 0.5
        assert safe_mid("Qwen/Qwen3-8B") == "Qwen3-8B"

    def test_rows_without_commercial_fields_are_local(self):
        """A row that says nothing about provider or cost unit is a local Ollama model priced in
        compute proxies with logprobs."""
        meta = model_meta_from_list(MODEL_LIST)["Big"]
        assert meta["provider"] == "ollama"
        assert meta["cost_unit"] == "relative_param_pct"
        assert meta["logprobs"] is True
        assert meta["backend"] is None and meta["base_url"] is None and meta["decoding"] is None

    def test_cost_is_converted_to_one_unit_before_models_are_compared(self):
        """`cost_input` means a compute proxy on a local row and dollars per million tokens on a
        commercial one. Comparing 0.08 against 2.0 as if they were the same number would make the local
        model look 25x cheaper when it is in fact more than a thousand times cheaper, which is how the
        `cost` axis stops working in a mixed pool.
        """
        from orchelio_core.utility import (
            COST_UNIT_USD,
            LOCAL_USD_PER_RELATIVE,
            cost_pair,
            model_cost,
        )

        local = {"cost_input": 0.08, "cost_output": 0.40}            # no cost_unit = compute proxy
        haiku = {"cost_input": 0.10, "cost_output": 0.50, "cost_unit": COST_UNIT_USD}

        # a commercial row is already in dollars and passes through untouched
        assert cost_pair(haiku) == (0.10, 0.50)
        # a local row is multiplied, so the heaviest local model lands at 1% of the cheapest API
        assert cost_pair(local) == (0.08 * LOCAL_USD_PER_RELATIVE, 0.40 * LOCAL_USD_PER_RELATIVE)
        assert cost_pair(local)[0] == pytest.approx(0.10 * 0.01)

        # the same prompt therefore costs the local model ~1% of the API, not ~80%
        a = model_cost(1000, 100, local)
        b = model_cost(1000, 100, haiku)
        assert a / b == pytest.approx(LOCAL_USD_PER_RELATIVE * 0.8, rel=1e-6)
        assert a < b / 50

        # order among local models is kept, because they all get the same multiplier
        tiny = {"cost_input": 0.0027, "cost_output": 0.0135}
        assert model_cost(1000, 100, tiny) < model_cost(1000, 100, local)
        ratio_before = 0.08 / 0.0027
        assert (cost_pair(local)[0] / cost_pair(tiny)[0]) == pytest.approx(ratio_before)

    def test_commercial_row_carries_the_fields_the_backend_needs(self):
        """The commercial fields are carried through: without them the product could not tell a real
        price from a compute proxy nor which vendor serves a model."""
        meta = model_meta_from_list([
            {"family": "claude", "name": "claude-haiku-5-5", "alias": "claude-haiku-5-5",
             "reason_effort": "medium", "provider": "anthropic", "backend": "messages",
             "cost_input": 0.10, "cost_output": 0.50, "cost_unit": "usd_per_mtok",
             "price_tiers": [{"over_input_tokens": 100000, "cost_input": 0.5, "cost_output": 2.5}],
             "context_window": 1000000, "logprobs": False, "rpm": 30, "concurrency": 4,
             "attribution": ["user_id"], "decoding": {"effort": "medium", "temperature": None}},
        ])
        # the thinking effort is part of the statistics key, as the measurement wrote it
        assert set(meta) == {"claude-haiku-5-5_medium"}
        m = meta["claude-haiku-5-5_medium"]
        assert m["provider"] == "anthropic" and m["backend"] == "messages"
        assert m["cost_unit"] == "usd_per_mtok" and m["cost_input"] == 0.10
        assert m["price_tiers"][0]["over_input_tokens"] == 100000
        assert m["context_window"] == 1000000
        assert m["logprobs"] is False          # no confidence gate can be built from this model
        assert m["decoding"] == {"effort": "medium", "temperature": None}
        assert m["rpm"] == 30 and m["concurrency"] == 4 and m["attribution"] == ["user_id"]

    def test_light_pool_from_the_speed_tables(self, tmp_path):
        """The daemon's pool: model list + speed tables, no statistics (those stay on the cloud)."""
        speed = tmp_path / "speed_latest.csv"
        speed.write_text(
            "datetime,model,alias,latency_ms,chars_per_sec,sec_per_in_token,sec_per_out_token,overhead_ms\n"
            "x,org/Big,big,2000,16,0.015,0.177,\n"
            "x,org/Mid,mid,600,90,0.0007,0.0041,573.8\n")
        by_task = tmp_path / "speed_by_task_latest.csv"
        by_task.write_text("model,task,out_tokens_p50\norg/Big,gen,270\norg/Big,mc,\n")   # blank → skipped
        pool = load_pool(model_list=MODEL_LIST, speed_csv=speed, speed_by_task_csv=by_task, version="test")
        assert pool.model_ids == ["Big", "Mid"] and pool.stats == {} and pool.table == {}
        assert pool.speed_by_name["org/Big"]["sec_per_out_token"] == 0.177
        assert pool.speed_by_name["org/Big"]["decode_tps"] is None       # column absent → None, not crash
        # the per-request constant c rides along as overhead_ms (blank for a local model)
        assert pool.speed_by_name["org/Big"]["overhead_ms"] is None
        assert pool.speed_by_name["org/Mid"]["overhead_ms"] == 573.8
        from orchelio_core.utility import model_time_sec
        assert model_time_sec(100, 3, pool.speed_by_name["org/Mid"]) == pytest.approx(
            0.5738 + 100 * 0.0007 + 3 * 0.0041)                   # a 3-token answer still takes 0.66 s
        assert model_time_sec(100, 3, pool.speed_by_name["org/Big"]) == pytest.approx(1.5 + 0.531)
        assert pool.out_tok_by_task == {("org/Big", "gen"): 270.0}
        assert pool.mid_of_alias("mid") == "Mid" and pool.mid_of_alias("nope") is None
        assert pool.version == "test"

    def test_restricted_keeps_stats_drops_meta(self):
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={"MATH": {"Big": {}, "Mid": {}}})
        r = pool.restricted(["Mid", "NotInstalled"])
        assert r.model_ids == ["Mid"] and r.stats == pool.stats
        assert pool.restricted(None) is pool

    def test_missing_speed_tables_give_an_empty_light_pool(self, tmp_path):
        pool = load_pool(model_list=MODEL_LIST, speed_csv=tmp_path / "none.csv",
                         speed_by_task_csv=tmp_path / "none2.csv")
        assert pool.model_ids == ["Big", "Mid"] and pool.speed_by_name == {} and pool.version == "unknown"


class TestConstants:
    def test_dataset_format_table_unchanged(self):
        assert DATASET_FORMAT["MMLU"] == "mc" and DATASET_FORMAT["EvalPlus_MBPP"] == "code"


class TestDeclaredCommercial:
    """Self-declared commercial models (contract §7). A commercial declaration carries a real price,
    so it is used as-is instead of the pool's compute-proxy median, and its speed comes from the
    commercial rows."""

    POOL = [
        {"name": "org/Local", "alias": "local:8b", "cost_input": 0.08, "cost_output": 0.40},
        {"name": "vendor/Api", "alias": "api-1", "cost_input": 1.0, "cost_output": 5.0,
         "provider": "openai", "backend": "responses", "cost_unit": "usd_per_mtok", "logprobs": False},
    ]
    SPEED = {"org/Local": {"sec_per_in_token": 0.015, "sec_per_out_token": 0.177},
             "vendor/Api": {"sec_per_in_token": 0.0001, "sec_per_out_token": 0.002}}

    def _pool(self):
        from orchelio_core.pool import Pool, model_meta_from_list
        return Pool(meta_by_mid=model_meta_from_list(self.POOL), stats={"CODE": {}},
                    stats_by_format={"CODE": {"code": {}}}, table={}, speed_by_name=dict(self.SPEED),
                    out_tok_by_task={}, version="t")

    def test_commercial_row_keeps_its_price_and_unit(self):
        from orchelio_core.declared import pool_with_declared
        from orchelio_core.utility import cost_pair
        rows = [{"id": "gpt-new", "quality": 9, "provider": "openai",
                 "price": {"input": 2.5, "output": 10.0}, "backend": None, "base_url": None},
                {"id": "my-ft:latest", "quality": 7, "provider": "ollama"}]
        p = pool_with_declared(self._pool(), rows)
        api, local = p.meta_by_mid["gpt-new"], p.meta_by_mid["my-ft:latest"]
        assert api["cost_input"] == 2.5 and api["cost_output"] == 10.0
        assert api["cost_unit"] == "usd_per_mtok" and api["provider"] == "openai"
        assert cost_pair(api) == (2.5, 10.0)                  # dollars, never scaled
        # the local declaration gets the local rows' median, in compute proxies
        assert local["cost_unit"] == "relative_param_pct" and local["provider"] == "ollama"
        assert local["cost_input"] == 0.08 and cost_pair(local)[0] < 0.08
        # accuracy is quality x 10 for both, in every slot
        assert p.stats["CODE"]["gpt-new"]["accuracy"] == 90.0
        assert p.stats_by_format["CODE"]["code"]["my-ft:latest"]["accuracy"] == 70.0
        # speed: the commercial declaration borrows the commercial row, the local one the local row
        assert p.speed_by_name["gpt-new"]["sec_per_out_token"] == 0.002
        assert p.speed_by_name["my-ft:latest"]["sec_per_out_token"] == 0.177
        # no commercial API returns logprobs, so a declared one cannot be a confidence-gate member
        assert api["logprobs"] is False and local["logprobs"] is True

    def test_commercial_without_price_is_refused(self):
        import pytest

        from orchelio_core.declared import RuleModelError, pool_with_declared
        with pytest.raises(RuleModelError, match="needs `price`"):
            pool_with_declared(self._pool(), [{"id": "x", "quality": 5, "provider": "openai"}])

    def test_as_dicts_carries_the_commercial_fields_and_filters_by_provider(self):
        from orchelio.schemas.rules import RuleModel
        from orchelio_core.declared import as_dicts, is_local
        items = [RuleModel.model_validate({"ref": {"provider": "mistral", "model": "large"}, "quality": 8,
                                           "price": {"input": 2, "output": 6},
                                           "backend": "openai_compat",
                                           "base_url": "https://api.mistral.ai/v1"}),
                 RuleModel.model_validate({"ref": {"provider": "ollama", "model": "mine"}, "quality": 7})]
        rows = as_dicts(items)
        assert [r["provider"] for r in rows] == ["mistral", "ollama"]
        assert rows[0]["price"] == {"input": 2.0, "output": 6.0}
        assert rows[0]["backend"] == "openai_compat" and rows[0]["base_url"].endswith("/v1")
        assert not is_local(rows[0]) and is_local(rows[1])
        assert [r["id"] for r in as_dicts(items, provider="ollama")] == ["mine"]


# ── the speed axis of a streamed request is what the reader feels
#
# Completion time already counts thinking (thinking tokens are part of the billed output), so a thinking
# model is correctly slower. What completion time gets wrong is the *streamed* case: the wait ends at the
# first visible character, and the measured display rates (156–977 ch/s) outrun a reader (7–20 ch/s) by
# 8–60x, so everything after that character is barely felt. `ttft_ms` is the measured time to the first
# character — 92% of the total for grok-4.3 on the probe's answer, 28% for claude-sonnet-5-5 — and the
# felt time is `ttft + k(total − ttft)` with k = FELT_STREAM_WEIGHT.
#
# It is a time and not a share of the total on purpose: a share measured on one probe stops being true
# as soon as the answer has another length, and measured against real requests a share is 33% too slow
# on a 500-token answer and 28% too fast on a one-sentence one.
class TestFeltSpeedAxis:
    RATES = {"sec_per_in_token": 0.001, "sec_per_out_token": 0.01, "overhead_ms": 500.0}

    def _rates(self, ttft_ms=None, **extra):
        from orchelio_core.utility import model_time_sec
        r = dict(self.RATES, **extra)
        if ttft_ms is not None:
            r["ttft_ms"] = ttft_ms
        return r, model_time_sec

    def test_completion_time_is_unchanged_by_default(self):
        r, model_time_sec = self._rates(385.0)
        assert model_time_sec(100, 50, r) == pytest.approx(0.5 + 0.1 + 0.5)       # 1.1 s
        # the row carries a first-character time, but a non-streamed request ignores it
        assert model_time_sec(100, 50, r) == model_time_sec(100, 50, self.RATES)

    def test_a_row_without_a_measurement_keeps_the_completion_time(self):
        """No first-character measurement in the row → the completion time, streamed or not."""
        r, model_time_sec = self._rates(None)
        assert model_time_sec(100, 50, r, streaming=True) == model_time_sec(100, 50, r)

    def test_streaming_prices_only_the_wait_before_the_first_character(self):
        from orchelio_core.utility import FELT_STREAM_WEIGHT
        k = FELT_STREAM_WEIGHT
        r, model_time_sec = self._rates(385.0)                                   # haiku-like
        total = model_time_sec(100, 50, r)                                       # 1.1 s
        assert model_time_sec(100, 50, r, streaming=True) == pytest.approx(
            0.385 + k * (total - 0.385))

    def test_the_same_model_on_a_longer_answer_keeps_the_same_dead_wait(self):
        """The wait before the first character does not grow with the answer, so a 10x longer answer
        must add only streaming time, priced at k (a share of the total would scale the wait too)."""
        r, model_time_sec = self._rates(385.0)
        short = model_time_sec(100, 50, r, streaming=True)
        long_ = model_time_sec(100, 500, r, streaming=True)
        from orchelio_core.utility import FELT_STREAM_WEIGHT
        assert long_ - short == pytest.approx(FELT_STREAM_WEIGHT * 450 * 0.01)
        # a share of the total would scale the whole thing, dead wait included
        assert long_ < short * 3

    def test_a_longer_prompt_pushes_the_first_character_out(self):
        """Reading the prompt is part of the wait, so a request 400 tokens longer than the probe's
        prompt waits 400 x sec_per_in_token longer for its first character."""
        from orchelio_core.utility import ttft_sec
        r, _ = self._rates(385.0, ttft_in_tokens=100.0)
        assert ttft_sec(100, r) == pytest.approx(0.385)
        assert ttft_sec(500, r) == pytest.approx(0.385 + 400 * 0.001)
        assert ttft_sec(0, r) == pytest.approx(0.285)
        assert ttft_sec(0, dict(r, ttft_in_tokens=None)) == pytest.approx(0.385)   # no length → as it is
        assert ttft_sec(100, self.RATES) is None                                   # no measurement

    def test_a_thinking_model_barely_benefits_from_streaming(self):
        """grok-4.3 waits for almost the whole request before speaking: streaming does not excuse it."""
        thinker, model_time_sec = self._rates(1056.0)      # 96% of the 1.1 s total
        speaker, _ = self._rates(385.0)                    # 35%
        t_think = model_time_sec(100, 50, thinker, streaming=True)
        t_speak = model_time_sec(100, 50, speaker, streaming=True)
        total = model_time_sec(100, 50, thinker)
        assert t_think > 0.95 * total              # almost all of it is still waiting
        assert t_speak < 0.60 * total              # the reader starts reading early
        assert t_think > t_speak                   # the thinking model stays the slower one

    def test_felt_time_edges(self):
        from orchelio_core.utility import FELT_STREAM_WEIGHT, felt_time_sec
        assert felt_time_sec(None, 0.5) is None
        assert felt_time_sec(2.0, None) == pytest.approx(2.0)          # no measurement → completion
        assert felt_time_sec(2.0, 2.0) == pytest.approx(2.0)           # all wait → nothing to discount
        assert felt_time_sec(2.0, 0.0) == pytest.approx(2.0 * FELT_STREAM_WEIGHT)   # no wait at all
        assert felt_time_sec(2.0, 9.0) == pytest.approx(2.0)           # held inside [0, total]
        assert felt_time_sec(2.0, -5.0) == pytest.approx(2.0 * FELT_STREAM_WEIGHT)
        assert felt_time_sec(2.0, 1.0, k=0.0) == pytest.approx(1.0)    # k is overridable for study

    def test_a_model_that_must_be_loaded_waits_in_full(self):
        """A local model that is not resident: the load happens before it can say anything, so those
        6 seconds are felt in full and only the streaming tail is discounted. `ttft_ms` was measured
        warm, which is why `ttft_sec` adds the row's `reload_s` to it."""
        from orchelio_core.utility import FELT_STREAM_WEIGHT, model_time_sec, ttft_sec
        r = dict(self.RATES, ttft_ms=900.0, reload_s=6.0)
        total = 0.5 + 0.1 + 0.5 + 6.0                                    # 7.1 s
        assert ttft_sec(100, r) == pytest.approx(6.9)
        assert model_time_sec(100, 50, r, streaming=True) == pytest.approx(
            6.9 + FELT_STREAM_WEIGHT * (total - 6.9))
        # a resident copy of the same model feels far faster, which is the point of the penalty
        assert model_time_sec(100, 50, dict(r, reload_s=0.0), streaming=True) < 1.0
