import pytest
from src.utils.time_utils import (
    epoch_to_datetime,
    datetime_to_epoch,
    time_str_to_epoch,
    epoch_to_date_str,
    get_date_folder,
    is_trace_available,
    parse_window_from_instruction,
    expand_window,
)


class TestEpochConversions:
    def test_epoch_to_datetime(self):
        ts = 1647738546
        result = epoch_to_datetime(ts)
        assert result == "2022-03-20 09:09:06"

    def test_datetime_to_epoch(self):
        dt_str = "2022-03-20 09:09:06"
        result = datetime_to_epoch(dt_str)
        assert result == 1647738546

    def test_roundtrip(self):
        ts = 1647741299
        dt = epoch_to_datetime(ts)
        back = datetime_to_epoch(dt)
        assert back == ts

    def test_time_str_to_epoch(self):
        result = time_str_to_epoch("2022-03-20", "09:09")
        assert result == 1647738540


class TestDateFolder:
    def test_epoch_to_date_str(self):
        assert epoch_to_date_str(1647705600) == "2022-03-20"
        assert epoch_to_date_str(1647792000) == "2022-03-21"

    def test_get_date_folder(self):
        assert get_date_folder(1647705600) == "2022_03_20"
        assert get_date_folder(1647792000) == "2022_03_21"


class TestTraceAvailability:
    def test_march_20_full_coverage(self):
        assert is_trace_available("2022-03-20", 1647791999) is True

    def test_march_21_before_8am(self):
        ts = datetime_to_epoch("2022-03-21 07:59:00")
        assert is_trace_available("2022-03-21", ts) is True

    def test_march_21_after_8am(self):
        ts = datetime_to_epoch("2022-03-21 08:01:00")
        assert is_trace_available("2022-03-21", ts) is False


class TestParseWindow:
    def test_parse_single_failure(self):
        instr = (
            "The cloud service system, cloudbed-1, experienced one failure "
            "within the time range of March 20, 2022, from 09:00 to 09:30."
        )
        date_str, w_start, w_end = parse_window_from_instruction(instr)
        assert date_str == "2022-03-20"
        assert w_start == time_str_to_epoch("2022-03-20", "09:00")
        assert w_end == time_str_to_epoch("2022-03-20", "09:30")

    def test_parse_march_21(self):
        instr = (
            "The cloud service system, cloudbed-2, experienced a failure "
            "within the time range of March 21, 2022, from 11:30 to 12:00."
        )
        date_str, w_start, w_end = parse_window_from_instruction(instr)
        assert date_str == "2022-03-21"
        assert w_start == time_str_to_epoch("2022-03-21", "11:30")

    def test_invalid_instruction_raises(self):
        with pytest.raises(ValueError):
            parse_window_from_instruction("no time window here")


class TestExpandWindow:
    def test_expand_with_pre_window(self):
        t_start = time_str_to_epoch("2022-03-20", "09:00")
        t_end = time_str_to_epoch("2022-03-20", "09:30")
        result = expand_window(t_start, t_end, 30)
        expected_start = time_str_to_epoch("2022-03-20", "08:30")
        assert result == (expected_start, t_end)
