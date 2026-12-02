import hashlib
from io import BytesIO

import pandas as pd


# 이번 프로젝트에서 허용할 최대 CSV 크기
MAX_CSV_SIZE = 5 * 1024 * 1024  # 5MB

# 이번 프로젝트에서 허용할 최대 품목 수
MAX_CSV_ROWS = 5000


# CSV에 반드시 있어야 하는 열
REQUIRED_COLUMNS = {
    "item_code",
    "item_name",
    "supplier",
    "base_date",
    "current_stock",
    "safety_stock",
    "daily_usage",
    "depletion_date",
    "next_inbound_date",
    "planned_quantity",
    "completed_quantity",
    "expected_completion_date",
    "due_date",
}


# 날짜 형식으로 변환해야 하는 열
DATE_COLUMNS = [
    "base_date",
    "depletion_date",
    "next_inbound_date",
    "expected_completion_date",
    "due_date",
]


# 숫자 형식으로 변환해야 하는 열
NUMBER_COLUMNS = [
    "current_stock",
    "safety_stock",
    "daily_usage",
    "planned_quantity",
    "completed_quantity",
]


def calculate_file_hash(file_bytes):
    """
    업로드 파일의 내용을 기준으로 SHA-256 해시값을 생성합니다.

    파일명이 같더라도 내용이 다르면 다른 해시값이 생성됩니다.
    """

    return hashlib.sha256(file_bytes).hexdigest()


def validate_and_load_csv(file_bytes):
    """
    CSV 파일을 읽고 다음 항목을 검사합니다.

    1. 파일 크기
    2. CSV 읽기 가능 여부
    3. 필수 열 존재 여부
    4. 빈 데이터 여부
    5. 최대 행 수
    6. 품목코드 누락 여부
    7. 중복 품목코드
    8. 숫자 형식
    9. 음수 데이터
    10. 날짜 형식
    11. 완료수량과 계획수량 관계
    """

    # 1. 파일 크기 검사
    if len(file_bytes) > MAX_CSV_SIZE:
        raise ValueError(
            "CSV 파일은 최대 5MB까지 업로드할 수 있습니다."
        )

    # 2. CSV 읽기
    try:
        dataframe = pd.read_csv(
            BytesIO(file_bytes),
            encoding="utf-8-sig",
        )

    except UnicodeDecodeError as error:
        raise ValueError(
            "CSV 인코딩을 읽을 수 없습니다. "
            "UTF-8 형식으로 저장해 주세요."
        ) from error

    except Exception as error:
        raise ValueError(
            "CSV 파일을 읽을 수 없습니다. "
            "파일 형식을 확인해 주세요."
        ) from error

    # 열 이름 앞뒤 공백 제거
    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    # 3. 필수 열 검사
    missing_columns = (
        REQUIRED_COLUMNS
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "다음 필수 열이 누락되었습니다: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    # 4. 빈 데이터 검사
    if dataframe.empty:
        raise ValueError(
            "CSV 파일에 품목 데이터가 없습니다."
        )

    # 5. 최대 행 수 검사
    if len(dataframe) > MAX_CSV_ROWS:
        raise ValueError(
            "CSV는 최대 5,000개 품목까지 "
            "처리할 수 있습니다."
        )

    # 품목코드와 문자열 열 정리
    dataframe["item_code"] = (
        dataframe["item_code"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    dataframe["item_name"] = (
        dataframe["item_name"]
        .astype("string")
        .str.strip()
    )

    dataframe["supplier"] = (
        dataframe["supplier"]
        .astype("string")
        .str.strip()
    )

    # 6. 빈 품목코드 검사
    empty_item_codes = (
        dataframe["item_code"].isna()
        | dataframe["item_code"].eq("")
        | dataframe["item_code"].eq("<NA>")
    )

    if empty_item_codes.any():
        raise ValueError(
            "품목코드가 비어 있는 행이 있습니다."
        )

    # 7. 중복 품목코드 검사
    duplicate_codes = dataframe.loc[
        dataframe["item_code"].duplicated(
            keep=False
        ),
        "item_code",
    ].dropna().unique().tolist()

    if duplicate_codes:
        raise ValueError(
            "중복 품목코드가 있습니다: "
            + ", ".join(
                sorted(duplicate_codes)
            )
        )

    # 8. 숫자 형식 검사
    for column in NUMBER_COLUMNS:
        original_values = dataframe[column].copy()

        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        invalid_rows = dataframe[column].isna()

        if invalid_rows.any():
            invalid_values = (
                original_values[invalid_rows]
                .astype(str)
                .tolist()
            )

            raise ValueError(
                f"{column} 열에 숫자가 아닌 값이 있습니다: "
                + ", ".join(invalid_values[:5])
            )

        # 9. 음수 검사
        if (dataframe[column] < 0).any():
            raise ValueError(
                f"{column} 열에 음수가 있습니다."
            )

    # 계획수량이 0이면 완료율 계산 불가
    if (
        dataframe["planned_quantity"] == 0
    ).any():
        raise ValueError(
            "계획수량은 0보다 커야 합니다."
        )

    # 10. 날짜 형식 검사
    for column in DATE_COLUMNS:
        original_values = dataframe[column].copy()

        dataframe[column] = pd.to_datetime(
            dataframe[column],
            errors="coerce",
        )

        invalid_rows = dataframe[column].isna()

        if invalid_rows.any():
            invalid_values = (
                original_values[invalid_rows]
                .astype(str)
                .tolist()
            )

            raise ValueError(
                f"{column} 열에 잘못된 날짜가 있습니다: "
                + ", ".join(invalid_values[:5])
            )

    # 11. 완료수량이 계획수량보다 큰 경우 검사
    invalid_quantity = (
        dataframe["completed_quantity"]
        > dataframe["planned_quantity"]
    )

    if invalid_quantity.any():
        invalid_codes = dataframe.loc[
            invalid_quantity,
            "item_code",
        ].tolist()

        raise ValueError(
            "완료수량이 계획수량보다 큰 품목이 있습니다: "
            + ", ".join(invalid_codes)
        )

    return dataframe