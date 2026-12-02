import json
import logging
import sys
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from config import SETTINGS


LOGGER_NAME = "supply_chain_ai"


class JsonFormatter(logging.Formatter):
    """
    로컬 터미널과 Cloud Logging에서 읽을 수 있는
    JSON 한 줄 로그를 생성합니다.
    """

    def format(self, record):
        payload = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "environment": SETTINGS.environment,
            "app_version": SETTINGS.app_version,
        }

        structured_data = getattr(
            record,
            "structured_data",
            {},
        )

        if isinstance(structured_data, dict):
            payload.update(
                _sanitize_mapping(
                    structured_data
                )
            )

        return json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
        )


def _sanitize_value(value):
    if value is None:
        return None

    if isinstance(
        value,
        (str, int, float, bool),
    ):
        return value

    if isinstance(value, dict):
        return _sanitize_mapping(value)

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [
            _sanitize_value(item)
            for item in value
        ]

    return str(value)


def _sanitize_mapping(mapping):
    blocked_keys = {
        "google_api_key",
        "api_key",
        "authorization",
        "password",
        "secret",
        "user_question",
        "prompt",
    }

    sanitized = {}

    for key, value in mapping.items():
        normalized_key = str(key).lower()

        if normalized_key in blocked_keys:
            sanitized[str(key)] = "[REDACTED]"
            continue

        sanitized[str(key)] = (
            _sanitize_value(value)
        )

    return sanitized


def configure_logging():
    logger = logging.getLogger(
        LOGGER_NAME
    )

    if logger.handlers:
        return logger

    logger.setLevel(
        getattr(
            logging,
            SETTINGS.log_level,
            logging.INFO,
        )
    )

    handler = logging.StreamHandler(
        sys.stdout
    )
    handler.setFormatter(
        JsonFormatter()
    )

    logger.addHandler(handler)
    logger.propagate = False

    return logger


LOGGER = configure_logging()


def new_request_id():
    return uuid4().hex


def start_timer():
    return perf_counter()


def elapsed_ms(started_at):
    return round(
        (perf_counter() - started_at)
        * 1000,
        2,
    )


def log_event(
    event_name,
    *,
    level="INFO",
    **fields,
):
    """
    사용자 질문 원문과 API 키를 남기지 않고
    운영 이벤트만 구조화하여 기록합니다.
    """

    numeric_level = getattr(
        logging,
        str(level).upper(),
        logging.INFO,
    )

    structured_data = {
        "event": event_name,
        **fields,
    }

    LOGGER.log(
        numeric_level,
        event_name,
        extra={
            "structured_data": (
                structured_data
            )
        },
    )
