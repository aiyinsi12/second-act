import pytest

from api_test_support import cleanup_databases


@pytest.fixture(autouse=True)
def isolated_api_databases():
    """One test may reopen tmp_path's DB; cleanup waits until that test ends."""
    try:
        yield
    finally:
        cleanup_databases()
