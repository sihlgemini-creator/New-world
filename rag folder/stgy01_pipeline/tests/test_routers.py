"""Every router across every branch, with crafted minimal states."""

from stgy01.routers import (
    router_audit,
    router_data_ingest,
    router_hawkeye,
    router_option_check,
    router_pnl,
    router_position_size,
    router_risk,
    router_signal_check,
)


class TestRouterDataIngest:
    def test_continue_when_fresh(self):
        assert router_data_ingest({"data_fresh": True, "data_error": None}) == "continue"

    def test_halt_when_stale(self):
        assert router_data_ingest({"data_fresh": False, "data_error": "stale"}) == "halt"

    def test_halt_on_error_even_if_fresh_flag_set(self):
        assert router_data_ingest({"data_fresh": True, "data_error": "boom"}) == "halt"


class TestRouterSignalCheck:
    def test_pass_when_confirmed(self):
        assert router_signal_check({"signal": {"status": "CONFIRMED"}}) == "pass"

    def test_fail_for_pending_discarded_no_signal(self):
        for status in ("PENDING", "DISCARDED", "NO_SIGNAL"):
            assert router_signal_check({"signal": {"status": status}}) == "fail"

    def test_halt_when_halted(self):
        assert router_signal_check({"signal": {"status": "CONFIRMED"}, "halted": True}) == "halt"


class TestRouterOptionCheck:
    def test_pass_when_ready(self):
        assert router_option_check({"option_plan": {"status": "READY"}}) == "pass"

    def test_fail_when_waiting_or_cancelled(self):
        for status in ("WAITING_COMPRESSION", "CANCELLED", "INVALID"):
            assert router_option_check({"option_plan": {"status": status}}) == "fail"

    def test_halt_when_halted(self):
        state = {"option_plan": {"status": "CANCELLED"}, "halted": True}
        assert router_option_check(state) == "halt"


class TestRouterHawkeye:
    def test_pass_when_passed(self):
        assert router_hawkeye({"hawkeye": {"passed": True}}) == "pass"

    def test_fail_when_not_passed(self):
        assert router_hawkeye({"hawkeye": {"passed": False}}) == "fail"

    def test_halt_when_halted(self):
        assert router_hawkeye({"hawkeye": {"passed": False}, "halted": True}) == "halt"


class TestRouterPositionSize:
    def test_continue(self):
        assert router_position_size({"halted": False}) == "continue"

    def test_halt(self):
        assert router_position_size({"halted": True}) == "halt"


class TestRouterRisk:
    def test_halt_on_breach(self):
        assert router_risk({"halted": True, "trade_candidate": True}) == "halt"

    def test_continue_with_candidate(self):
        assert router_risk({"halted": False, "trade_candidate": True}) == "continue"

    def test_pnl_without_candidate(self):
        assert router_risk({"halted": False, "trade_candidate": False}) == "pnl"


class TestRouterPnl:
    def test_alert_on_event(self):
        assert router_pnl({"pnl": {"event": "TARGET_HIT"}}) == "alert"
        assert router_pnl({"pnl": {"event": "STOP_HIT"}}) == "alert"

    def test_audit_on_none(self):
        assert router_pnl({"pnl": {"event": "NONE"}}) == "audit"
        assert router_pnl({}) == "audit"


class TestRouterAudit:
    def test_end_when_halted(self):
        assert router_audit({"halted": True, "market_open": True, "cycle": 1}) == "end"

    def test_end_when_market_closed(self):
        assert router_audit({"halted": False, "market_open": False, "cycle": 1}) == "end"

    def test_end_at_max_cycles(self):
        assert router_audit({"halted": False, "market_open": True, "cycle": 1,
                             "max_cycles_per_invoke": 1}) == "end"

    def test_loop_below_max_cycles(self):
        assert router_audit({"halted": False, "market_open": True, "cycle": 1,
                             "max_cycles_per_invoke": 5}) == "loop"
