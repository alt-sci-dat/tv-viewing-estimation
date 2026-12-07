import pytest

from tvest.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    session = get_spark(
        app_name="tvest-tests", master="local[2]", driver_memory="1g", shuffle_partitions=2
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
