"""`rules test "<text>"`: which rule a request takes, and why the others do not."""

from __future__ import annotations

from test_cli import make_service, run

from orchelio_daemon.glyphs import BAD, OK, WARN

RULES = ("routes:\n"
         "  - when: {regex: 'reply with a title for the chat'}\n    use: {provider: ollama, model: mid}\n"
         "  - when: {category: CODE}\n    use: {provider: ollama, model: big}\n"
         "  - when: {category: GENERAL, min_input_tokens: 4000}\n    use: {provider: ollama, model: big}\n"
         "  - when: {category: GENERAL}\n    use: {provider: ollama, model: nope}\n"
         "  - when: {category: GENERAL, priority: {quality: {min: 8}}}\n"
         "    use: {provider: ollama, model: big}\n"
         "  - when: {regex: '(?i)translate'}\n    use: dynamic\n"
         "fallback: dynamic\n")


class TestRulesTest:
    def test_each_rule_says_why(self, tmp_path):
        """The FakeDispatcher classifies everything GENERAL; the verdicts follow the file top-down."""
        svc = make_service(tmp_path, installed=["mid", "big"])
        (tmp_path / "routing_rules.yaml").write_text(RULES)
        code, text = run(["rules", "test", "What is the capital of France?"], svc)
        assert code == 0
        assert "category GENERAL, format gen" in text and "(default_priority)" in text
        assert "1. regex=reply with a title for the chat" in text and "regex is not found" in text
        assert "2. category=CODE" in text and "category is GENERAL, the rule wants CODE" in text
        assert "3. category=GENERAL, input_tokens>=4000" in text and "under min_input_tokens 4000" in text
        assert "4. category=GENERAL" in text and "matched, but ollama/nope cannot run here" in text
        assert "5. category=GENERAL, priority.quality>=8" in text and "outside the rule's range" in text
        assert "6. regex=(?i)translate" in text and "regex is not found" in text
        assert "→ AI Routing (no rule matched; fallback: dynamic)" in text and "not simulated" in text

    def test_priority_changes_the_answer(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        (tmp_path / "routing_rules.yaml").write_text(RULES)
        code, text = run(["rules", "test", "What is the capital of France?", "--priority", "quality"], svc)
        assert code == 0 and "5. category=GENERAL, priority.quality>=8" in text
        assert f"{OK} matched → ollama/big" in text and "→ ollama/big  decided by rule 5" in text
        assert "6. regex" in text and "(not reached)" in text
        code, text = run(["rules", "test", "x", "--priority", "9,1,0"], svc)
        assert code == 0 and "priority q=9 c=1 s=0 (--priority 9,1,0)" in text
        code, text = run(["rules", "test", "x", "--priority", "nonsense"], svc)
        assert code == 2

    def test_dynamic_rule_and_fixed_fallback(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        (tmp_path / "routing_rules.yaml").write_text(RULES)
        code, text = run(["rules", "test", "please translate this"], svc)
        assert "→ AI Routing by rule 6" in text
        (tmp_path / "routing_rules.yaml").write_text("routes: []\nfallback: {provider: ollama, model: mid}\n")
        svc.refresh_rules()
        code, text = run(["rules", "test", "anything"], svc)
        assert "→ ollama/mid  (no rule matched; fallback)" in text

    def test_aider_attachment_takes_the_fingerprint_rule(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid", "big"])
        (tmp_path / "routing_rules.yaml").write_text(
            "routes:\n  - when: {regex: '\\*file listing\\*'}\n    use: {provider: ollama, model: big}\n"
            "fallback: dynamic\n")
        code, text = run(["rules", "test", "write a sort function", "--tool", "aider"], svc)
        assert code == 0 and "as Aider sends it" in text
        assert "category GENERAL (Aider's instructions swamp the classifier" in text
        assert "+780 from Aider's instructions, measured" in text
        assert f"{OK} matched → ollama/big" in text
        code, text = run(["rules", "test", "write a sort function"], svc)
        assert "regex is not found" in text and "→ AI Routing" in text

    def test_no_text_and_no_file(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        code, text = run(["rules", "test"], svc)
        assert code == 2 and text.startswith(BAD)
        code, text = run(["rules", "test", "hello"], svc)
        assert code == 0 and text.startswith(WARN) and "no rules file" in text
