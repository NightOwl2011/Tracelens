import os

API_TITLE = os.getenv(
    "TRACELENS_API_TITLE",
    "TraceLens API",
)

API_VERSION = os.getenv(
    "TRACELENS_API_VERSION",
    "0.1.0",
)

API_DESCRIPTION = """
TraceLens is an AI-powered log anomaly detection
and incident investigation platform.

It uses statistical and machine-learning techniques
to identify unusual HDFS log behaviour.
"""