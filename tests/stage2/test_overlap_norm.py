"""Hand test for Config.overlap_norm (decision D22, Req 2.3, 2.6, 3.4).

The hand instance has one Player and one Game at the same coordinates, so the
distance is 0 and only the temporal filter matters:

- Player window 10:00 to 14:00 UTC, length 4 h.
- Game 13:00 to 15:00 UTC, length 2 h.
- Overlap 13:00 to 14:00 UTC, length 1 h.

``"game"`` gives 1 h / 2 h = 0.5 (the Req 3.4 formula). ``"player"`` gives
1 h / 4 h = 0.25. The threshold tau = 0.2 keeps the edge under both norms.
"""

from datetime import datetime, timezone

import pytest

from engine.cost import temporal_compat
from engine.eligibility import build_graph
from engine.model import Config, Game, Instance, Player, ValidationError
from engine.serialization import dumps, loads
from engine.timeutil import to_engine_time
from evaluation.runner import _config_from, _merged_tables, load_config

_LAT = 37.77
_LON = -122.42


def _utc(hour: int) -> datetime:
    return datetime(2025, 6, 2, hour, 0, tzinfo=timezone.utc)


def _config(overlap_norm: str = "game") -> Config:
    return Config(
        radius_mi=10.0,
        tau=0.2,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=0,
        overlap_norm=overlap_norm,
    )


def _instance(overlap_norm: str) -> Instance:
    player = Player(
        id="p1", lat=_LAT, lon=_LON, avail_start=_utc(10), avail_end=_utc(14)
    )
    game = Game(
        id="g1",
        lat=_LAT,
        lon=_LON,
        start=_utc(13),
        end=_utc(15),
        min_players=1,
        max_players=2,
    )
    return Instance(players=(player,), games=(game,), config=_config(overlap_norm))


def test_temporal_compat_normalizations():
    """'game' divides by the Game length, 'player' by the Player window length."""
    a = to_engine_time(_utc(10), "p1", "avail_start")
    b = to_engine_time(_utc(14), "p1", "avail_end")
    s = to_engine_time(_utc(13), "g1", "start")
    e = to_engine_time(_utc(15), "g1", "end")

    assert temporal_compat(a, b, s, e) == pytest.approx(0.5, abs=1e-12)
    assert temporal_compat(a, b, s, e, norm="game") == pytest.approx(0.5, abs=1e-12)
    assert temporal_compat(a, b, s, e, norm="player") == pytest.approx(0.25, abs=1e-12)


@pytest.mark.parametrize(
    ("overlap_norm", "expected_t"),
    [("game", 0.5), ("player", 0.25)],
)
def test_build_graph_uses_overlap_norm(overlap_norm, expected_t):
    """The Eligibility_Graph carries the T value for the configured norm."""
    graph = build_graph(_instance(overlap_norm))

    assert graph.t.shape == (1,)
    assert graph.t[0] == pytest.approx(expected_t, abs=1e-12)


def test_invalid_overlap_norm_rejected():
    """Config and temporal_compat reject any value other than 'game' or 'player'."""
    with pytest.raises(ValidationError) as exc:
        _config("both")
    assert ("Config", "overlap_norm") in {
        (entity, field) for entity, field, _ in exc.value.failures
    }

    with pytest.raises(ValidationError):
        temporal_compat(0, 10, 5, 20, norm="both")


def test_overlap_norm_round_trips_through_serialization():
    """A 'player' Config is written to JSON and read back unchanged (Req 2.6)."""
    text = dumps(_instance("player"))

    assert '"overlap_norm":"player"' in text
    assert loads(text).config.overlap_norm == "player"


_BASE_TOML = (
    "[config]\n"
    "radius_mi = 10.0\n"
    "tau = 0.2\n"
    "alpha = 0.5\n"
    "beta = 0.0\n"
    "gamma = 0.0\n"
)


def _config_from_toml(tmp_path, overlap_line: str) -> Config:
    """Load an experiment TOML through the runner's loader path to a Config."""
    (tmp_path / "base.toml").write_text(_BASE_TOML)
    exp = tmp_path / "exp.toml"
    exp.write_text(
        'id = "overlap-norm-test"\nbase = "base"\n\n[config]\n' + overlap_line + "\n"
    )
    tables = _merged_tables(load_config(exp))
    return _config_from(tables["config"], seed=0)


def test_toml_overlap_norm_player_is_read(tmp_path):
    """A TOML [config] with overlap_norm = "player" reaches Config.overlap_norm."""
    config = _config_from_toml(tmp_path, 'overlap_norm = "player"')
    assert config.overlap_norm == "player"


def test_toml_overlap_norm_bogus_raises_engine_validation_error(tmp_path):
    """A TOML overlap_norm = "bogus" fails with the same ValidationError as the engine."""
    with pytest.raises(ValidationError) as toml_exc:
        _config_from_toml(tmp_path, 'overlap_norm = "bogus"')
    with pytest.raises(ValidationError) as engine_exc:
        _config("bogus")
    assert toml_exc.value.failures == engine_exc.value.failures
