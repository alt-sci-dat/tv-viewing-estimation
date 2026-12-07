"""SparkSession factory tuned for laptop-scale ATUS data (~25k respondents)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from pyspark.sql import SparkSession

SUPPORTED_JAVA = (17, 21)


def _java_major(java_home: str) -> int | None:
    """Return the major version of the JDK at ``java_home``, or None if unknown."""
    release = Path(java_home) / "release"
    if not release.exists():
        return None
    match = re.search(r'JAVA_VERSION="(\d+)', release.read_text())
    return int(match.group(1)) if match else None


def ensure_supported_java() -> str:
    """Point JAVA_HOME at a Spark-supported JDK (17 or 21).

    Keeps an existing JAVA_HOME if it is already supported. On macOS, otherwise
    asks ``/usr/libexec/java_home`` for JDK 21, then 17.
    """
    current = os.environ.get("JAVA_HOME")
    if current and _java_major(current) in SUPPORTED_JAVA:
        return current
    if sys.platform == "darwin":
        for version in sorted(SUPPORTED_JAVA, reverse=True):
            result = subprocess.run(
                ["/usr/libexec/java_home", "-v", str(version)],
                capture_output=True,
                text=True,
                check=False,
            )
            home = result.stdout.strip()
            if result.returncode == 0 and _java_major(home) == version:
                os.environ["JAVA_HOME"] = home
                return home
    raise RuntimeError(
        f"Spark needs JDK {SUPPORTED_JAVA}; set JAVA_HOME to one of them "
        f"(found JAVA_HOME={current!r})."
    )


def get_spark(
    app_name: str = "tvest",
    master: str = "local[*]",
    driver_memory: str = "3g",
    shuffle_partitions: int = 8,
) -> SparkSession:
    """Create (or reuse) a local SparkSession.

    Driver memory must be set before the JVM starts, so call this before any
    other Spark code in the process.
    """
    ensure_supported_java()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    return (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
