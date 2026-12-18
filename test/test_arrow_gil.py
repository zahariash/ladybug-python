from __future__ import annotations

import threading
import time

import pytest
from conftest import (
    EXPORT_QUERY,
    EXPORT_SIDE,
    _using_capi_backend,
    start_conversion_and_wait_until_in_use,
)
from type_aliases import ConnDB


def test_arrow_export_lets_other_threads_run(conn_db_in_mem: ConnDB) -> None:
    # A guard on the C-API backend, whose ctypes calls already release the GIL.
    conn, _ = conn_db_in_mem
    # The first conversion imports pyarrow, which would count as time other threads ran.
    conn.execute("RETURN 1").get_as_arrow()
    result = conn.execute(EXPORT_QUERY)
    tables = []
    worker = threading.Thread(target=lambda: tables.append(result.get_as_arrow()))
    longest_stall = 0.0
    started = previous = time.monotonic()
    worker.start()
    while worker.is_alive():
        time.sleep(0.001)
        now = time.monotonic()
        longest_stall = max(longest_stall, now - previous)
        previous = now
    worker.join()
    elapsed = time.monotonic() - started
    assert tables[0].num_rows == EXPORT_SIDE * EXPORT_SIDE
    assert longest_stall < elapsed / 10, (longest_stall, elapsed)


@pytest.mark.parametrize("method", ["get_as_arrow", "get_as_pl"])
def test_result_refuses_other_threads_during_arrow_export(
    conn_db_in_mem: ConnDB, method: str
) -> None:
    if _using_capi_backend():
        pytest.skip("the in-use check is in the pybind result")
    conn, _ = conn_db_in_mem
    result = conn.execute(EXPORT_QUERY)
    worker, out = start_conversion_and_wait_until_in_use(result, method)
    worker.join()
    assert len(out[0]) == EXPORT_SIDE * EXPORT_SIDE
    assert not result.has_next()


def test_close_during_arrow_export(conn_db_in_mem: ConnDB) -> None:
    if _using_capi_backend():
        pytest.skip("the in-use check is in the pybind result")
    conn, _ = conn_db_in_mem
    result = conn.execute(EXPORT_QUERY)
    worker, out = start_conversion_and_wait_until_in_use(result, "get_as_arrow")
    result.close()
    conn.close()
    assert worker.is_alive(), "the conversion ended before the result was closed"
    worker.join()
    assert out[0].num_rows == EXPORT_SIDE * EXPORT_SIDE
