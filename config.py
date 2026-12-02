import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


# ---------------------------------------------------------
# 프로젝트 기본 경로
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------
# 환경변수 로드
#
# 로컬:
#   프로젝트 폴더의 .env 파일 사용
#
# Cloud Run:
#   Cloud Run 환경변수 및 Secret Manager 값 사용
#
# load_dotenv()는 이미 존재하는 환경변수를
# 기본적으로 덮어쓰지 않으므로 두 환경에서 함께 사용 가능
# ---------------------------------------------------------
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """
    애플리케이션 전반에서 사용하는 설정값을 관리합니다.

    API Key의 실제 값은 Settings에 저장하지 않고
    설정 여부만 저장합니다.
    """

    environment: str
    app_version: str
    agent_service_version: str
    gemini_model: str
    sample_csv_path: Path
    max_pdf_size: int
    log_level: str
    google_api_key_configured: bool


@lru_cache(maxsize=1)
def get_settings():
    """
    환경변수를 읽어 애플리케이션 설정 객체를 생성합니다.

    설정값은 한 번 생성한 뒤 캐시하여
    애플리케이션 전체에서 동일하게 사용합니다.
    """

    # 실행 환경
    environment = os.getenv(
        "APP_ENV",
        "local",
    ).strip()

    if not environment:
        environment = "local"

    # Gemini 모델
    gemini_model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.6-flash",
    ).strip()

    if not gemini_model:
        gemini_model = "gemini-3.6-flash"

    # 로그 레벨
    log_level = os.getenv(
        "LOG_LEVEL",
        "INFO",
    ).strip().upper()

    valid_log_levels = {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }

    if log_level not in valid_log_levels:
        log_level = "INFO"

    # API Key 설정 여부
    google_api_key = os.getenv(
        "GOOGLE_API_KEY",
        "",
    ).strip()

    return Settings(
        environment=environment,
        app_version="2026-08-13-v7",
        agent_service_version="2026-08-13-v7",
        gemini_model=gemini_model,
        sample_csv_path=(
            BASE_DIR
            / "data"
            / "sample_supply_chain.csv"
        ),
        max_pdf_size=10 * 1024 * 1024,
        log_level=log_level,
        google_api_key_configured=bool(
            google_api_key
        ),
    )


def ensure_google_api_key():
    """
    Gemini API Key가 실제로 필요한 시점에
    설정 여부를 확인합니다.

    API Key의 실제 값은 반환하지 않습니다.

    중요:
    이 함수는 config.py import 시점에 자동 실행하지 않고,
    Gemini 또는 Embedding을 실제 사용하는 함수에서
    명시적으로 호출합니다.
    """

    google_api_key = os.getenv(
        "GOOGLE_API_KEY",
        "",
    ).strip()

    if not google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY가 설정되지 않았습니다."
        )


# 애플리케이션에서 공통으로 사용하는 설정 객체
SETTINGS = get_settings()