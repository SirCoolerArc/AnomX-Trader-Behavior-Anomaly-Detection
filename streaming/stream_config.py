"""Shared streaming configuration (broker, topics, timeouts).

Single source for the Kafka/Redpanda connection settings, read from
`configs/config.yaml` so the producer, consumer, and API all agree. The
implementation of the pipeline lives in the weekwise `week9/` folder; this module
gives the spec-expected `streaming/` layout a single place for connection params.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io import load_config

_S = load_config()["streaming"]

BOOTSTRAP_SERVERS = _S["bootstrap_servers"]
EVENTS_TOPIC = _S["events_topic"]        # this project uses "events"
ALERTS_TOPIC = _S["alerts_topic"]
# The project brief suggests the name "anomx-events"; this project uses "events"
# (documented in the README). Alias kept for reference/compatibility.
ANOMX_EVENTS_TOPIC = EVENTS_TOPIC
CONSUMER_TIMEOUT_MS = 8000
REPLAY_DELAY_SEC = _S["replay_delay_sec"]
