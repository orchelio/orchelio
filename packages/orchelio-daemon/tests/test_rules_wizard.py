"""`rules init` as a dialogue, presets per tool, section markers.

The service is the CLI tests' one (FakeBackend, a two-model pool with GENERAL statistics = local
mode, so `recommend` has something to rank without a cloud). Answers are scripted through `ask`."""

from __future__ import annotations

from pathlib import Path

import yaml
from test_cli import make_service, run

from orchelio.branding import PACKAGE_NAME
from orchelio_daemon import cli
from orchelio_daemon import rules_wizard as rw
from orchelio_daemon.glyphs import BAD, OK, WARN

AIDER_MSG = [{"role": "user", "content": "日本の首都は？\n\nTo suggest changes to a file you MUST return the "
                                         "entire content of the updated file.\nYou MUST use this "
                                         "*file listing* format:\n\npath/to/filename.js\n```\n// ...\n```"}]
WEBUI_MSG = [{"role": "user", "content": "### Task:\nGenerate a concise, 3-5 word title ..."}]
PLAIN_MSG = [{"role": "user", "content": "What is the capital of France?"}]


def init(svc, *answers: str, argv: list[str] | None = None):
    """Run the dialogue with scripted answers; prompts land in the text too, as on a terminal."""
    lines: list[str] = []
    it = iter(answers)

    def ask(prompt: str) -> str:
        try:
            a = next(it)
        except StopIteration:
            a = ""               # Enter for everything after the scripted answers
        lines.append(prompt + a)
        return a

    code = cli.main(["rules", "init", *(argv or [])], service_factory=lambda s: svc, out=lines.append,
                    ask=ask, interactive=True)
    return code, "\n".join(lines)


class TestDialogue:
    def test_enter_all_the_way_writes_a_working_file(self, tmp_path):
        """Two questions, one choice per category, every one with a default. `all` takes the
        remaining defaults; the written file is what the daemon reads, section by section."""
        svc = make_service(tmp_path, installed=["mid", "big"])
        code, text = init(svc, "3 4", "1", "", "all", "")
        path = tmp_path / "routing_rules.yaml"
        assert code == 0 and path.exists()
        assert "1/2  Which tools will send requests?" in text and "2/2  If you had to choose" in text
        assert "Aider works differently from the other tools." in text        # only because 4 was picked
        assert "⚡ A fixed model decides in milliseconds" in text and "🛟  AI Routing falls back" in text
        assert "This goes to" in text and "[preset: open-webui 0.6.x]" in text
        assert "[preset: aider 0.86.2]" in text
        assert f"{OK} Wrote {path}" in text and "Same thing in one line:" in text
        assert f"{PACKAGE_NAME} rules init --preset open-webui,aider --priority cost" in text

        body = path.read_text(encoding="utf-8")
        rules = rw.validate(body)
        assert rw.is_ours(body)
        secs = {s.name: s for s in rw.sections(body)}
        assert set(secs) == {"open-webui", "aider", "by-category", "your-rules"}
        # the background rule sits first (a fingerprint beats a category), the catch-all names a model
        assert rules.routes[0].when.regex == "### Task:" and rules.routes[0].use.model == "mid"   # smallest
        assert rules.routes[1].when.regex == r"\*file listing\*"
        # "cost" + a local pick → GENERAL fixed to AI Routing's own pick (mid at q5 c5), the rest dynamic
        assert rw.routes_in(body) == {"GENERAL": "mid"}
        assert rules.default_priority.quality == 5 and rules.default_priority.cost == 5
        assert secs["by-category"].params["priority"] == "cost"
        assert "# - when: {min_input_tokens: 4000}" in body     # the commented examples stay in reach

        # `rules` labels the sections it finds
        code, text = run(["rules"], svc)
        assert code == 0 and "[preset: aider 0.86.2]" in text and "[by category]" in text

    def test_quality_defaults_to_ai_routing_everywhere(self, tmp_path):
        """For quality and speed the answer is choosing per request, so nothing is fixed by default."""
        svc = make_service(tmp_path, installed=["mid", "big"])
        code, text = init(svc, "1", "2", "all", "")
        assert code == 0
        body = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
        assert rw.routes_in(body) == {} and "MATH, CODE, SCIENCE, NLP, GENERAL → AI Routing" in body
        assert rw.validate(body).default_priority.quality == 10
        assert "Aider works differently" not in text        # not picked, not asked

    def test_a_typed_choice_overrides_the_default(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        # tools 1, quality (default = AI Routing everywhere); GENERAL is the last category: option 1 is
        # the selector's pick at quality — big (80 % vs 55 %)
        code, text = init(svc, "1", "2", "", "", "", "", "1", "")
        assert code == 0 and "1) big" in text and "  > 1  big" in text      # the answer, echoed
        body = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
        assert rw.routes_in(body) == {"GENERAL": "big"}

    def test_declined_confirmation_writes_nothing(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        code, text = init(svc, "1", "1", "all", "n")
        assert code == 1 and f"{WARN} nothing written" in text
        assert not (tmp_path / "routing_rules.yaml").exists()

    def test_ctrl_c_writes_nothing(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        lines: list[str] = []

        def ask(prompt):
            raise KeyboardInterrupt

        code = cli.main(["rules", "init"], service_factory=lambda s: svc, out=lines.append, ask=ask,
                        interactive=True)
        assert code == 1 and not (tmp_path / "routing_rules.yaml").exists()

    def test_seen_tools_are_the_default(self, tmp_path):
        """The daemon remembers which tools sent requests (by fingerprint, never the text); the
        dialogue starts from that instead of a blank form."""
        svc = make_service(tmp_path, installed=["mid"])
        svc.plan_for(AIDER_MSG, {"quality": 4, "cost": 3, "speed": 3})
        assert set(svc.tools_seen) == {"aider"}
        assert svc.store.meta_get("tools_seen")                          # persisted for the CLI process
        code, text = init(svc, "", "1", "", "all", "")
        assert code == 0 and "Seen in the last 7 days: 4" in text and "> [4] " in text   # the default
        assert rw.preset_in((tmp_path / "routing_rules.yaml").read_text(encoding="utf-8"), "aider")

    def test_unmeasured_model_is_declared(self, tmp_path):
        """A model the tables do not know can be chosen; the dialogue asks for a quality estimate
        and writes the `models:` block, the part of the file hardest to write by hand."""
        svc = make_service(tmp_path, installed=["mid", "my-finetune:latest"])
        # tools 1, cost, MATH..NLP default, GENERAL: "another model" is option 3 (mid, AI Routing, another)
        code, text = init(svc, "1", "1", "", "", "", "", "3", "1", "8", "32000", "")
        assert code == 0, text
        body = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
        rules = rw.validate(body)
        assert [m.ref.model for m in rules.models] == ["my-finetune:latest"]
        assert rules.models[0].quality == 8 and rules.models[0].context_window == 32000
        assert rw.routes_in(body) == {"GENERAL": "my-finetune:latest"}
        assert "--declare my-finetune:latest=8:32000" in text

    def test_others_writes_no_tool_section(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        code, text = init(svc, "5", "2", "all", "")
        assert code == 0 and "Others: no tool-specific section is written" in text
        assert [s.name for s in rw.sections((tmp_path / "routing_rules.yaml").read_text())] == \
            ["your-rules", "by-category"]


class TestWithoutAKey:
    """No Cloud API Key: nothing can be ranked, but a rule can still name any installed model."""

    def _service(self, tmp_path, installed):
        svc = make_service(tmp_path, installed=installed)
        svc.selector = svc.gains_fn = None               # the published daemon before `login`
        return svc

    def test_every_installed_model_is_offered_smallest_first(self, tmp_path):
        svc = self._service(tmp_path, ["big", "mid"])
        # tools 1, balanced, MATH default, CODE: option 2 (big), the rest default
        code, text = init(svc, "1", "4", "", "2", "", "", "", "")
        assert code == 0, text
        assert "   1) mid" in text and "   2) big" in text and "   3) no rule" in text
        assert "  > 2  big" in text and "  > 3  no rule" in text
        body = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
        assert rw.routes_in(body) == {"CODE": "big"}
        assert rw.validate(body).routes[0].use.model == "big"

    def test_ai_routing_is_not_recommended_and_the_key_is_mentioned_once(self, tmp_path):
        svc = self._service(tmp_path, ["mid", "big"])
        code, text = init(svc, "1", "1", "all", "")      # "cost" fixes nothing either: there is no pick
        assert code == 0, text
        assert "recommended" not in text and ") AI Routing" not in text
        assert text.count("/dev/keys") == 1
        assert "fallback: the cheapest model" in text
        assert rw.routes_in((tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")) == {}

    def test_an_unmeasured_model_can_still_be_chosen(self, tmp_path):
        svc = self._service(tmp_path, ["mid", "my-finetune:latest"])
        # MATH: "another model" is option 3 (mid, no rule, another)
        code, text = init(svc, "1", "4", "3", "1", "8", "", "all", "")
        assert code == 0, text
        body = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
        assert rw.routes_in(body) == {"MATH": "my-finetune:latest"}


class TestExistingFile:
    def test_add_keeps_the_rest_and_puts_the_tool_first(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        assert init(svc, "1", "1", "all", "")[0] == 0
        path = tmp_path / "routing_rules.yaml"
        before = path.read_text(encoding="utf-8")
        # default 1) add; tools: 3; (no aider → no further question)
        code, text = init(svc, "", "3")
        assert code == 0 and "is already there" in text and "1) Add a section" in text
        after = path.read_text(encoding="utf-8")
        names = [s.name for s in rw.sections(after)]
        assert names == ["plain", "open-webui", "your-rules", "by-category"]
        assert after.endswith(before[before.index("# >>> your-rules"):])       # untouched from there on
        assert rw.validate(after).routes[0].when.regex == "### Task:"

    def test_replace_one_section(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        assert init(svc, "4", "2", "", "all", "")[0] == 0
        path = tmp_path / "routing_rules.yaml"
        assert rw.preset_in(path.read_text(), "aider").params["catch_all"] == "big"
        # 2) replace → section 1 (aider) → catch-all option 2 (AI Routing)
        code, text = init(svc, "2", "1", "2", "")
        assert code == 0, text
        assert rw.preset_in(path.read_text(), "aider").params["catch_all"] == "dynamic"
        assert "Same thing in one line" not in text          # a replace has no flag form

    def test_start_over_keeps_a_backup(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        assert init(svc, "1", "1", "all", "")[0] == 0
        path = tmp_path / "routing_rules.yaml"
        code, text = init(svc, "3", "1", "2", "all", "")
        assert code == 0 and "kept as routing_rules.yaml.bak" in text
        assert (tmp_path / "routing_rules.yaml.bak").exists()
        assert rw.validate(path.read_text()).default_priority.quality == 10

    def test_a_hand_written_file_is_carried_over(self, tmp_path):
        """A file this command did not write cannot be spliced; starting over keeps its routes in a
        `your-rules` section (comments lost, said so) and the original as .bak."""
        svc = make_service(tmp_path, installed=["mid", "big"])
        path = tmp_path / "routing_rules.yaml"
        path.write_text("# mine\nroutes:\n  - when: {format: code}\n    use: {provider: ollama, model: big}\n"
                        "fallback: {provider: ollama, model: mid}\n", encoding="utf-8")
        code, text = init(svc, "", "3")                  # add → refused for a foreign file
        assert code == 2 and f"{BAD}" in text and "not written by this command" in text
        code, text = init(svc, "3", "1", "1", "all", "")
        assert code == 0 and "comments were not carried over" in text
        body = path.read_text(encoding="utf-8")
        rules = rw.validate(body)
        assert rules.routes[0].when.format == "code" and rules.routes[0].use.model == "big"  # yours first
        assert rules.fallback != "dynamic" and rules.fallback.model == "mid"     # their fallback survives
        assert "# mine" not in body and (tmp_path / "routing_rules.yaml.bak").read_text().startswith("# mine")


class TestFlags:
    def test_flags_skip_the_dialogue(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        code, text = run(["rules", "init", "--preset", "open-webui,aider", "--priority", "cost",
                          "--route", "GENERAL=big", "--aider-catch-all", "big", "--yes"], svc)
        assert code == 0 and "1/2" not in text and f"{OK} Wrote" in text
        body = (tmp_path / "routing_rules.yaml").read_text(encoding="utf-8")
        assert rw.routes_in(body) == {"GENERAL": "big"}
        assert rw.preset_in(body, "aider").params["catch_all"] == "big"

    def test_no_terminal_means_flags(self, tmp_path):
        """Docker, CI, a pipe: no dialogue, the flag form is shown instead."""
        svc = make_service(tmp_path, installed=["mid"])
        lines: list[str] = []
        code = cli.main(["rules", "init"], service_factory=lambda s: svc, out=lines.append, interactive=False)
        text = "\n".join(lines)
        assert code == 2 and "no terminal to ask on" in text and "--preset" in text
        assert not (tmp_path / "routing_rules.yaml").exists()

    def test_a_model_not_installed_is_refused(self, tmp_path):
        """Silently skipping it would change where requests go; nothing is written instead."""
        svc = make_service(tmp_path, installed=["mid"])
        code, text = run(["rules", "init", "--route", "CODE=qwen2.5-coder:3b", "--yes"], svc)
        assert code == 2 and "not installed here" in text and not (tmp_path / "routing_rules.yaml").exists()
        code, text = run(["rules", "init", "--route", "NONSENSE=mid", "--yes"], svc)
        assert code == 2 and "--route takes CATEGORY=model" in text
        code, text = run(["rules", "init", "--preset", "vim", "--yes"], svc)
        assert code == 2 and "unknown preset" in text

    def test_existing_file_needs_force_or_a_preset(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        assert run(["rules", "init", "--yes"], svc)[0] == 0
        code, text = run(["rules", "init", "--route", "GENERAL=mid", "--yes"], svc)
        assert code == 2 and "add --force" in text
        code, text = run(["rules", "init", "--preset", "continue", "--yes"], svc)
        assert code == 0 and rw.preset_in((tmp_path / "routing_rules.yaml").read_text(), "continue")
        code, text = run(["rules", "init", "--route", "GENERAL=mid", "--force", "--yes"], svc)
        assert code == 0 and (tmp_path / "routing_rules.yaml.bak").exists()

    def test_print_writes_nothing(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        code, text = run(["rules", "init", "--preset", "open-webui", "--print"], svc)
        assert code == 0 and "# >>> preset: open-webui" in text
        assert not (tmp_path / "routing_rules.yaml").exists()
        assert rw.validate(text).routes[0].use.model == "mid"


class TestPresetsAndUpdate:
    def test_presets_listing_and_detail(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        code, text = run(["rules", "presets"], svc)
        assert code == 0 and "aider" in text and "0.86.2" in text and "open-webui" in text
        code, text = run(["rules", "presets", "aider"], svc)
        assert code == 0 and "fingerprint" in text and "# >>> preset: aider" in text
        code, text = run(["rules", "presets", "emacs"], svc)
        assert code == 2 and f"{BAD}" in text

    def test_update_replaces_a_section_but_not_an_edited_one(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        assert run(["rules", "init", "--preset", "open-webui", "--yes"], svc)[0] == 0
        path = tmp_path / "routing_rules.yaml"
        code, text = run(["rules", "update", "open-webui"], svc)
        assert code == 0 and "already what the preset writes today" in text
        # a bigger model installed since → the section is regenerated ... the smallest is still mid,
        # so simulate drift by editing the generated line, then expect the guard
        body = path.read_text(encoding="utf-8")
        edited = body.replace("use: {provider: ollama, model: mid}", "use: {provider: ollama, model: big}", 1)
        path.write_text(edited, encoding="utf-8")
        svc.refresh_rules()
        code, text = run(["rules", "update", "open-webui"], svc)
        assert code == 1 and "edited by hand" in text and path.read_text() == edited
        svc = make_service(tmp_path, installed=["mid", "big"])
        code, text = run(["rules", "update", "open-webui", "--force"], svc)
        assert code == 0 and "model: mid" in path.read_text()
        code, text = run(["rules", "update", "aider"], svc)
        assert code == 2 and "has no section for aider" in text


class TestDetection:
    def test_fingerprints(self):
        assert rw.detect_tool(AIDER_MSG) == "aider"
        assert rw.detect_tool(WEBUI_MSG) == "open-webui"
        assert rw.detect_tool([{"role": "user", "content": "Given the following... please reply with a title "
                                                            "for the chat that is 3-4 words in length"}]) \
            == "continue"
        assert rw.detect_tool(PLAIN_MSG) is None

    def test_serve_hint_once_and_status_line(self, tmp_path):
        """The daemon says once that a preset exists for a tool it sees, and `status` keeps saying
        which seen tools have no section yet. Neither changes any routing."""
        svc = make_service(tmp_path, installed=["mid"])
        notes: list[str] = []
        svc.notice = notes.append
        pri = {"quality": 4, "cost": 3, "speed": 3}
        svc.plan_for(AIDER_MSG, pri)
        svc.plan_for(AIDER_MSG, pri)
        svc.plan_for(PLAIN_MSG, pri)
        assert len(notes) == 1 and notes[0].startswith(WARN) and "Aider detected" in notes[0]
        assert f"{PACKAGE_NAME} rules init --preset aider" in notes[0]
        code, text = run(["status"], svc)
        assert "Tools seen (7 days): Aider (no preset yet:" in text
        assert run(["rules", "init", "--preset", "aider", "--yes"], svc)[0] == 0
        code, text = run(["status"], svc)
        assert "Aider (preset in place)" in text
        # a tool whose section is in place is not nagged about on a fresh daemon either
        svc2 = make_service(tmp_path, installed=["mid"])
        notes2: list[str] = []
        svc2.notice = notes2.append
        svc2.plan_for(AIDER_MSG, pri)
        assert notes2 == []


class TestRendering:
    def test_sections_round_trip_and_labels(self):
        ctx = rw.Context(rules_path=Path("/x/routing_rules.yaml"),
                         candidates=[rw.Candidate("small", "ollama", 0.1),
                                     rw.Candidate("api", "openai", 9.0)],
                         unmeasured=[], tools_seen={}, recommend=lambda c, p: ([], ""), has_cloud=True)
        ch = rw.Choices(presets=["continue", "open-webui", "aider"], priority="quality",
                        routes={"CODE": "small"}, aider_catch_all="api")
        text = rw.render_file(ctx, ch)
        rules = rw.validate(text)
        assert [s.name for s in rw.sections(text)] == ["continue", "open-webui", "aider", "your-rules",
                                                       "by-category"]
        assert rw.section_labels(text) == ["preset: continue 1.x", "preset: open-webui 0.6.x",
                                           "preset: aider 0.86.2", "by category"]
        aider = [r for r in rules.routes if r.when.regex == r"\*file listing\*"][0]
        assert aider.use.provider == "openai" and aider.use.model == "api"
        assert yaml.safe_load(text)["default_priority"] == {"quality": 10, "cost": 0, "speed": 0}
        for s in rw.sections(text):
            if s.kind == "preset":
                assert not rw.section_edited(text, s)



class TestTerminalAsk:
    def test_prompt_without_a_default_falls_back_to_input(self, monkeypatch):
        """Only prompts shaped `... [default] ` get the in-bracket editor; the rest use input()."""
        monkeypatch.setattr("builtins.input", lambda prompt: "typed")
        assert rw.terminal_ask("Write it? [Y/n] > ") == "typed"
        assert rw._PROMPT.match("> [2 4] ").group("default") == "2 4"
        assert rw._PROMPT.match("  > [1] ").group("prefix") == "  > "
        assert rw._PROMPT.match("Its context window (Enter to skip): ") is None



class TestAiderScope:
    def test_chores_only_match_aider_requests(self):
        """A sum or a translation typed in another tool must not take Aider's chore rules."""
        import re
        tail = "\n\nYou MUST use this *file listing* format:\n```\n```"
        assert re.search(rw.AIDER_ARITHMETIC_REGEX, "4234+67878785は？" + tail)
        assert not re.search(rw.AIDER_ARITHMETIC_REGEX, "4234+67878785は？")
        assert re.search(rw.AIDER_TRANSLATION_REGEX, "この文を翻訳して: hello" + tail)
        assert re.search(rw.AIDER_TRANSLATION_REGEX, "Translate this" + tail)
        assert not re.search(rw.AIDER_TRANSLATION_REGEX, "この英文を日本語に翻訳して: hello")
        # the rendered section parses and keeps both conditions
        ctx = rw.Context(rules_path=Path("/x/routing_rules.yaml"),
                         candidates=[rw.Candidate("qwen2-math:7b", "ollama", 0.3),
                                     rw.Candidate("gemma3:4b", "ollama", 0.2),
                                     rw.Candidate("api", "openai", 9.0)],
                         unmeasured=[], tools_seen={}, recommend=lambda c, p: ([], ""), has_cloud=True)
        text = rw.render_file(ctx, rw.Choices(presets=["aider"], aider_catch_all="api"))
        rules = rw.validate(text)
        assert rules.routes[0].when.regex == rw.AIDER_ARITHMETIC_REGEX
        assert rules.routes[1].when.regex == rw.AIDER_TRANSLATION_REGEX
        assert rules.routes[1].when.max_input_tokens == 850


class TestDeclaredTemplates:
    """Every written file carries commented `models:` templates: adding a model the cloud has not
    measured should be uncommenting a line, not looking the format up."""

    def _written(self, tmp_path, **over):
        ctx = rw.Context(rules_path=tmp_path / "routing_rules.yaml",
                         candidates=[rw.Candidate("mid", "ollama", 0.1)], unmeasured=[], tools_seen={},
                         recommend=lambda c, p: ([], ""), has_cloud=True)
        return rw.render_file(ctx, rw.Choices(**over))

    def test_the_four_vendors_and_some_oss_are_in_the_comment(self, tmp_path):
        body = self._written(tmp_path)
        for vendor in ("openai", "anthropic", "google", "xai"):
            assert f"#   - ref: {{provider: {vendor}, model:" in body
        assert "#     price: {input: 2.50, output: 10.00}" in body          # commercial needs a price
        for oss in ("my-finetune:latest", "gemma3:12b", "mistral-nemo:12b", "deepseek-r1:8b",
                    "llama3.3:70b", "mixtral:8x7b"):
            assert f"#   - ref: {{provider: ollama, model: {oss}}}" in body
        assert "#     backend: openai_compat" in body and "#     base_url:" in body   # a new vendor
        assert "providers set <vendor>" in body and "rules check" in body
        # the templates are comments, so the file still parses and declares nothing
        assert rw.validate(body).models == []

    def test_the_templates_name_no_measured_model(self, tmp_path):
        """Declaring a model that is in the tables is an error, so a `models:` template must not invite
        one. (A measured model as a rule's `use:` is fine and appears elsewhere in the file.)"""
        body = self._written(tmp_path)
        declared_refs = [ln for ln in body.split("\n") if ln.startswith("#   - ref:")]
        assert len(declared_refs) == 11                      # 6 local + 4 vendors + 1 new vendor
        # the measured models are read from the shipped table, so that a model measured later makes this
        # test fail instead of leaving a template that breaks the file of whoever uncomments it
        import json

        from orchelio_daemon.settings import PACKAGE_DATA
        shipped = json.loads((PACKAGE_DATA / "models.json").read_text(encoding="utf-8"))["models"]
        measured = {m["alias"] for m in shipped}
        assert len(measured) >= 41 and {"phi4:14b", "gpt-oss:20b", "qwen3:8b", "gpt-6.1-sol"} <= measured
        # an Ollama tag may carry a quantisation suffix in the table (qwen3:4b-q4_K_M): compare the
        # name the user would type as well
        measured |= {a.split("-q")[0] for a in measured if ":" in a}
        for name in sorted(measured):
            assert not any(f"model: {name}}}" in ln for ln in declared_refs), name

    def test_every_local_template_is_absent_from_the_shipped_table(self):
        """The same check from the other side: each local example name, against the shipped table."""
        import json
        import re

        from orchelio_daemon.settings import PACKAGE_DATA
        shipped = json.loads((PACKAGE_DATA / "models.json").read_text(encoding="utf-8"))["models"]
        measured = {m["alias"] for m in shipped}
        names = [m.group(1) for ln in rw.DECLARED_EXAMPLES
                 if (m := re.search(r"provider: ollama, model: ([^}]+)\}", ln))]
        assert names == ["my-finetune:latest", "gemma3:12b", "mistral-nemo:12b", "deepseek-r1:8b",
                         "llama3.3:70b", "mixtral:8x7b"]
        for name in names:
            assert name not in measured, f"{name} is measured now: pick another example"

    def test_a_real_declaration_keeps_a_short_pointer_to_them(self, tmp_path):
        body = self._written(tmp_path, declared={"mine:latest": (7.0, 32000)})
        rules = rw.validate(body)
        assert [m.ref.model for m in rules.models] == ["mine:latest"]
        assert "# More you could add under the `models:` above:" in body
        assert "providers set <vendor>" in body
        # the examples are there too, and only the real block is uncommented
        assert "#   - ref: {provider: openai, model: gpt-x-new}" in body
        assert body.count("\nmodels:") == 1 and "\n# models:" not in body
