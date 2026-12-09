"""Settings: where per-user files live."""
class TestDefaultConfigDir:
    """Windows keeps its own convention (%APPDATA%\\orchelio); XDG_CONFIG_HOME wins everywhere."""

    def test_posix_is_dot_config(self, monkeypatch, tmp_path):
        from orchelio_daemon import settings as st
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.setattr(st.sys, "platform", "darwin")
        monkeypatch.setattr(st.Path, "home", classmethod(lambda cls: tmp_path))
        assert st.default_config_dir() == tmp_path / ".config" / "orchelio"

    def test_windows_is_appdata(self, monkeypatch, tmp_path):
        from orchelio_daemon import settings as st
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.setattr(st.sys, "platform", "win32")
        monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
        assert st.default_config_dir() == tmp_path / "AppData" / "Roaming" / "orchelio"
        monkeypatch.delenv("APPDATA")
        monkeypatch.setattr(st.Path, "home", classmethod(lambda cls: tmp_path))
        assert st.default_config_dir() == tmp_path / "AppData" / "Roaming" / "orchelio"

    def test_xdg_wins_on_every_os(self, monkeypatch, tmp_path):
        from orchelio_daemon import settings as st
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        for plat in ("win32", "linux", "darwin"):
            monkeypatch.setattr(st.sys, "platform", plat)
            assert st.default_config_dir() == tmp_path / "xdg" / "orchelio"
