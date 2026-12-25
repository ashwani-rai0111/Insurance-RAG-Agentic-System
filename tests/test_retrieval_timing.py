from app.agent.graph import _timed_node
from app.retrieval.timing import StageTimer, time_stage


def test_stage_timer_records_milliseconds():
    timer = StageTimer()
    with timer.stage("embed"):
        pass
    assert timer.ms["embed"] >= 0


def test_time_stage_is_a_noop_without_an_active_timer():
    with time_stage("retrieve.embed"):
        pass


def test_timed_node_keeps_inner_stage_timings():
    def node(state):
        return {"answer": "ok", "step_timings": {"retrieve.embed": 120.0}}

    wrapped = _timed_node("retrieve", node)
    out = wrapped({"step_timings": {}})
    assert out["answer"] == "ok"
    assert out["step_timings"]["retrieve.embed"] == 120.0
    assert out["step_timings"]["retrieve"] >= 0
