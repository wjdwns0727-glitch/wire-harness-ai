import re


# ---------------------------------------------------------
# 품목코드 인식 규칙
#
# 다음과 같은 표현을 모두 WH-202 형식으로 정규화합니다.
#
# WH-202
# WH–202
# WH—202
# WH 202
# WH202
# ---------------------------------------------------------
ITEM_CODE_PATTERN = re.compile(
    r"WH\s*[-‐-‒–—]?\s*(\d{3})",
    re.IGNORECASE,
)


# ---------------------------------------------------------
# 위험등급 질문 인식 규칙
#
# 기존 agent_service.py와 rag_module.py가 각각
# 인식하던 표현을 하나로 통합했습니다.
# ---------------------------------------------------------
GRADE_PATTERNS = {
    "위험": [
        "위험등급이위험",
        "위험등급:위험",
        "위험인품목",
        "위험품목",
        "등급이위험",
    ],
    "주의": [
        "위험등급이주의",
        "위험등급:주의",
        "주의인품목",
        "주의품목",
        "등급이주의",
    ],
    "정상": [
        "위험등급이정상",
        "위험등급:정상",
        "정상인품목",
        "정상품목",
        "등급이정상",
    ],
}


def extract_item_codes(question):
    """
    사용자 질문에서 와이어 하네스 품목코드를 추출합니다.

    다양한 대시 문자와 공백을 허용하고,
    결과는 WH-000 형식으로 정규화합니다.

    예:
        WH202
        WH 202
        WH-202
        WH–202

    모두:
        WH-202
    """

    matched_numbers = ITEM_CODE_PATTERN.findall(
        str(question)
    )

    normalized_codes = {
        f"WH-{number}"
        for number in matched_numbers
    }

    return sorted(normalized_codes)


def extract_requested_grade(question):
    """
    사용자 질문에서 요청한 위험등급
    '위험', '주의', '정상'을 추출합니다.

    해당되는 위험등급 표현이 없으면 None을 반환합니다.
    """

    normalized_question = re.sub(
        r"\s+",
        "",
        str(question),
    )

    for grade, patterns in GRADE_PATTERNS.items():
        if any(
            pattern in normalized_question
            for pattern in patterns
        ):
            return grade

    return None