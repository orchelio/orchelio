"""`rules check`: the silent mistakes in routing_rules.yaml."""

from __future__ import annotations

from test_cli import make_service, run

from orchelio_daemon import rules_check as rc
from orchelio_daemon.glyphs import BAD, OK, WARN

M = rc.Machine(installed={"mid", "big", "mine"}, providers_with_key={"openai"},
               measured={"mid", "big", "sol"}, tools_seen={"aider"}, has_cloud=True,
               provider_of=lambda a: "openai" if a == "sol" else "ollama")


def findings(text: str, m: rc.Machine = M) -> list[str]:
    return [f"{f.level}:{f.where}:{f.message}|{f.action or ''}" for f in rc.check(text, m)]


class TestCheck:
    def test_clean_file_has_no_findings(self):
        text = ("routes:\n  - when: {category: CODE}\n    use: {provider: ollama, model: mid}\n"
                "  - when: {regex: '(?i)translate|翻訳'}\n    use: {provider: ollama, model: big}\n"
                "fallback: dynamic\n")
        assert findings(text) == []

    def test_unreadable_file_is_one_error(self):
        out = findings("routes:\n  - when: {}\n    use: nonsense\n")
        assert out[0].startswith("error:file:cannot be read")

    def test_rules_that_never_run(self):
        text = ("routes:\n  - when: {category: CODE}\n    use: {provider: ollama, model: nope}\n"
                "  - when: {category: MATH}\n    use: {provider: anthropic, model: sol}\n"
                "  - when: {category: NLP}\n    use: {provider: ollama, model: big}\n"
                "fallback: dynamic\nconstraints:\n  deny: ['ollama/big']\n")
        out = findings(text)
        assert any("rule 1" in f and "not installed" in f for f in out)
        assert any("rule 2" in f and "no Provider API Key for anthropic" in f
                   and "providers set anthropic" in f for f in out)
        assert any("rule 3" in f and "denied by `constraints`" in f for f in out)

    def test_shadowed_rule(self):
        """An earlier rule that matches everything a later one matches makes it unreachable — unless
        the earlier rule cannot run (then the router skips it and the later one is reached)."""
        text = ("routes:\n  - when: {category: CODE}\n    use: {provider: ollama, model: mid}\n"
                "  - when: {category: CODE, min_input_tokens: 4000}\n"
                "    use: {provider: ollama, model: big}\n"
                "fallback: dynamic\n")
        out = findings(text)
        assert any("rule 2" in f and "never reached" in f and "rule 1" in f for f in out)
        text2 = text.replace("model: mid", "model: nope")
        out2 = findings(text2)
        assert not any("never reached" in f for f in out2)
        from orchelio_daemon import rules_wizard as rw
        assert rc.covers(*[r.when for r in rw.validate(text).routes])

    def test_regex_that_catches_a_tools_text(self):
        """The Aider mistake: `code|file` in a rule takes every Aider request."""
        text = ("routes:\n  - when: {regex: '(?i)code|file'}\n    use: {provider: ollama, model: mid}\n"
                "fallback: dynamic\n")
        out = findings(text)
        aider = [f for f in out if "Aider" in f]
        assert aider and aider[0].startswith("warn:") and "seen here in the last 7 days" in aider[0]
        # a tool not seen is a note, not a warning
        out2 = findings(text, rc.Machine(installed={"mid"}, providers_with_key=set(), measured={"mid"}))
        assert [f for f in out2 if "Aider" in f][0].startswith("note:")
        # an earlier rule carrying the tool's fingerprint takes its requests first → a note, not a warning
        text4 = ("routes:\n  - when: {regex: '\\*file listing\\*'}\n    use: {provider: ollama, model: mid}\n"
                 "  - when: {regex: '(?i)code|file'}\n    use: {provider: ollama, model: mid}\n"
                 "fallback: dynamic\n")
        out4 = [f for f in findings(text4) if "Aider" in f]
        assert len(out4) == 1 and out4[0].startswith("note:") and "takes those requests first" in out4[0]
        # the preset's own fingerprint is not a collision
        text3 = ("routes:\n  - when: {regex: '\\*file listing\\*'}\n"
                 "    use: {provider: ollama, model: mid}\nfallback: dynamic\n")
        assert not any("Aider" in f for f in findings(text3))

    def test_regex_matching_everything(self):
        text = ("routes:\n  - when: {regex: '.*'}\n    use: {provider: ollama, model: mid}\n"
                "fallback: dynamic\n")
        assert any("matches the empty string" in f for f in findings(text))

    def test_dynamic_without_a_cloud_api_key(self):
        m = rc.Machine(installed={"mid"}, providers_with_key=set(), measured={"mid"}, has_cloud=False)
        text = "routes:\n  - when: {category: CODE}\n    use: dynamic\nfallback: dynamic\n"
        out = findings(text, m)
        assert any("rule 1" in f and "cloud API key" in f for f in out)
        assert any("fallback" in f and "cloud API key" in f for f in out)

    def test_fixed_fallback_that_cannot_run_is_an_error(self):
        text = "routes: []\nfallback: {provider: ollama, model: nope}\n"
        out = findings(text)
        assert out and out[0].startswith("error:fallback") and "no_candidates" in out[0]

    def test_declared_models(self):
        """Local declarations need the model installed; commercial ones need a key for the vendor and,
        for a vendor outside the table, a `backend`."""
        text = ("models:\n  - ref: {provider: ollama, model: mine}\n    quality: 7\n"
                "  - ref: {provider: ollama, model: ghost}\n    quality: 7\n"
                "  - ref: {provider: openai, model: gpt-new}\n    quality: 9\n"
                "    price: {input: 2.5, output: 10}\n"
                "  - ref: {provider: mistral, model: large}\n    quality: 8\n"
                "    price: {input: 2, output: 6}\n"
                "routes: []\nfallback: dynamic\n")
        out = findings(text)
        assert not any("models (ollama/mine)" in f for f in out)
        assert any("models (ollama/ghost)" in f and "not installed" in f for f in out)
        # openai has a key here and is in the table → nothing to say
        assert not any("models (openai/gpt-new)" in f for f in out)
        # mistral: no key, and not in the table so it must declare a backend
        assert any("models (mistral/large)" in f and "no Provider API Key for mistral" in f for f in out)
        assert any(f.startswith("error:models (mistral/large)") and "must say `backend`" in f for f in out)
        text2 = ("models:\n  - ref: {provider: ollama, model: mid}\n    quality: 7\nroutes: []\n"
                 "fallback: dynamic\n")
        assert any(f.startswith("error:models (ollama/mid)") for f in findings(text2))

    def test_constraints_leaving_nothing(self):
        text = "routes: []\nfallback: dynamic\nconstraints:\n  allow: ['ollama/zzz*']\n"
        assert any(f.startswith("error:constraints") for f in findings(text))

    def test_unclosed_section(self):
        text = ("routes:\n# >>> preset: aider 0.86.2 {}\n  - when: {category: CODE}\n    use: dynamic\n"
                "fallback: dynamic\n")
        assert any("never closed" in f for f in findings(text))


class TestCommand:
    def test_rules_check_command(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        code, text = run(["rules", "check"], svc)
        assert code == 1 and text.startswith(WARN) and "no rules file" in text
        path = tmp_path / "routing_rules.yaml"
        path.write_text("routes:\n  - when: {category: CODE}\n    use: {provider: ollama, model: mid}\n"
                        "fallback: dynamic\n")
        code, text = run(["rules", "check"], svc)
        assert code == 0 and f"{OK} {path} reads as 1 route(s)" in text and "nothing found" in text
        path.write_text("routes:\n  - when: {regex: '(?i)code|file'}\n"
                        "    use: {provider: ollama, model: mid}\n"
                        "  - when: {category: CODE}\n    use: {provider: ollama, model: big}\n"
                        "fallback: dynamic\n")
        code, text = run(["rules", "check"], svc)
        assert code == 1 and f"{WARN} rule 2" in text and "not installed" in text
        assert "note: rule 1" in text and "Aider" in text       # Aider not seen here → a note
        path.write_text("routes:\n  - when: {}\n    use: x\n")
        code, text = run(["rules", "check"], svc)
        assert code == 2 and text.startswith(BAD) and "cannot be read" in text



class TestMistakes:
    """A broken file says which line (a raw pydantic dump names no line)."""

    BROKEN = ("routes:\n"
              "  - when: {category: NLP}\n"
              "    uze: {provider: ollama, model: mid}\n"
              "  - when: {category: CODE}\n"
              "    use: {provider: ollama, model: big}\n"
              "\n"
              "fallback: dynamic1\n")

    def test_pydantic_errors_get_lines_and_plain_words(self):
        from orchelio_daemon import rules_wizard as rw
        try:
            rw.validate(self.BROKEN)
        except Exception as err:
            e = err
        else:
            raise AssertionError("expected a validation error")
        ms = rc.mistakes(self.BROKEN, e)
        by = {(m.line, m.message[:12]): m for m in ms}
        assert (3, "unknown key ") in by and "did you mean `use`" in by[(3, "unknown key ")].message
        assert any(m.line == 2 and "`use` is missing" in m.message for m in ms)   # the item starts on line 2
        fb = [m for m in ms if m.path == "fallback"]
        assert len(fb) == 1 and fb[0].line == 7 and "must be `dynamic`" in fb[0].message
        assert fb[0].source == "fallback: dynamic1"
        text = "\n".join(rc.explain_error(self.BROKEN, e))
        assert "line 7    fallback: dynamic1" in text and "↳ fallback: must be `dynamic`" in text
        summary = rc.summary_error(self.BROKEN, e)
        assert summary.startswith("line 2: routes[0]: `use` is missing") and "(+2 more)" in summary

    def test_yaml_syntax_error_has_its_line(self):
        bad = "routes:\n  - when: {category: CODE\n    use: dynamic\n"
        try:
            __import__("yaml").safe_load(bad)
        except Exception as err:
            ms = rc.mistakes(bad, err)
        assert ms[0].line == 3 and ms[0].message.startswith("YAML syntax")
        assert "started on line 2" in ms[0].message          # where the unclosed `{` is

    def test_check_and_rules_commands_show_the_lines(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        path = tmp_path / "routing_rules.yaml"
        path.write_text(self.BROKEN)
        code, text = run(["rules", "check"], svc)
        assert code == 2 and "3 mistake(s)" in text
        assert "line 3    uze:" in text and "did you mean `use`" in text
        code, text = run(["rules"], svc)
        assert code == 2 and "line 7    fallback: dynamic1" in text
        svc.refresh_rules()
        assert svc.rules_error and "line 2: " in svc.rules_error and "(+2 more)" in svc.rules_error
