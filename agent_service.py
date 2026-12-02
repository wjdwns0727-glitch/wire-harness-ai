import ast
import json
from functools import lru_cache

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI

from config import SETTINGS, ensure_google_api_key
from query_utils import (
    extract_item_codes,
    extract_requested_grade,
)

CSV_OPERATION_KEYWORDS = [
    "품목",
    "재고",
    "현재재고",
    "안전재고",
    "재고소진",
    "입고",
    "생산",
    "생산완료",
    "완료율",
    "납기",
    "지연",
    "위험등급",
    "위험 품목",
    "주의 품목",
    "정상 품목",
    "협력사",
    "대응안",
]

MAX_ROWS_FOR_LLM = 30
AGENT_SERVICE_VERSION = SETTINGS.agent_service_version

def extract_suppliers(question, dataframe):
    if dataframe is None:
        return []

    supplier_values = (
        dataframe["supplier"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    matched_suppliers = [
        supplier
        for supplier in supplier_values
        if supplier in str(question)
    ]

    return sorted(matched_suppliers)


def is_csv_operation_question(question):
    question_text = str(question)
    return any(keyword in question_text for keyword in CSV_OPERATION_KEYWORDS)


def format_date(value):
    if pd.isna(value):
        return "확인 불가"

    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def list_to_text(values):
    if isinstance(values, (list, tuple)):
        if not values:
            return "없음"
        return " / ".join(str(value) for value in values)

    if pd.isna(values):
        return "없음"

    return str(values)



def extract_response_text(response):
    """
    Gemini/LangChain 응답에서 사용자에게 보여줄 텍스트만 추출합니다.

    응답이 문자열, dict, list, AIMessage 또는 문자열로 직렬화된
    list/dict 형태여도 text 내용만 반환합니다.
    """

    def parse_serialized(value):
        if not isinstance(value, str):
            return value

        text = value.strip()

        if not text:
            return ""

        if text[0] not in "[{":
            return text

        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                continue

            if parsed != value:
                return parsed

        return text

    def extract(value, depth=0):
        if depth > 8 or value is None:
            return []

        if hasattr(value, "content") and not isinstance(
            value, (str, dict, list, tuple)
        ):
            return extract(value.content, depth + 1)

        if isinstance(value, str):
            parsed = parse_serialized(value)

            if parsed is not value and not isinstance(parsed, str):
                return extract(parsed, depth + 1)

            cleaned = value.strip()
            return [cleaned] if cleaned else []

        if isinstance(value, dict):
            text_value = value.get("text")

            if text_value is not None:
                return extract(text_value, depth + 1)

            content_value = value.get("content")

            if content_value is not None:
                return extract(content_value, depth + 1)

            message_value = value.get("message")

            if message_value is not None:
                return extract(message_value, depth + 1)

            return []

        if isinstance(value, (list, tuple)):
            parts = []

            for block in value:
                parts.extend(extract(block, depth + 1))

            return parts

        text_attribute = getattr(value, "text", None)

        if callable(text_attribute):
            try:
                text_attribute = text_attribute()
            except Exception:
                text_attribute = None

        if text_attribute is not None:
            return extract(text_attribute, depth + 1)

        return []

    parts = extract(response)
    unique_parts = []

    for part in parts:
        cleaned = str(part).strip()

        if cleaned and cleaned not in unique_parts:
            unique_parts.append(cleaned)

    return "\n\n".join(unique_parts).strip()


def build_structured_context(dataframe):
    context_blocks = []

    for _, row in dataframe.iterrows():
        base_date = format_date(row["base_date"])
        depletion_date = format_date(row["depletion_date"])
        next_inbound_date = format_date(row["next_inbound_date"])
        expected_completion_date = format_date(
            row["expected_completion_date"]
        )
        due_date = format_date(row["due_date"])
        risk_reasons_text = list_to_text(row["risk_reasons"])
        recommended_actions_text = list_to_text(
            row["recommended_actions"]
        )

        item_context = "\n".join(
            [
                f"품목코드: {row['item_code']}",
                f"품목명: {row['item_name']}",
                f"협력사: {row['supplier']}",
                f"데이터 기준일: {base_date}",
                f"현재재고: {int(row['current_stock']):,}개",
                f"안전재고: {int(row['safety_stock']):,}개",
                f"일평균 사용량: {int(row['daily_usage']):,}개",
                f"예상 재고소진일: {depletion_date}",
                f"다음 입고예정일: {next_inbound_date}",
                f"계획수량: {int(row['planned_quantity']):,}개",
                f"완료수량: {int(row['completed_quantity']):,}개",
                f"생산완료율: {float(row['completion_rate']):.1f}%",
                f"예상 생산완료일: {expected_completion_date}",
                f"고객 납기일: {due_date}",
                f"Python 계산 위험등급: {row['risk_grade']}",
                f"판단 근거: {risk_reasons_text}",
                f"권장 대응안: {recommended_actions_text}",
            ]
        )

        context_blocks.append(item_context)

    return "\n\n--- 품목 구분 ---\n\n".join(context_blocks)


@lru_cache(maxsize=1)
def get_structured_data_llm():
    ensure_google_api_key()

    return ChatGoogleGenerativeAI(
        model=SETTINGS.gemini_model,
        max_retries=2,
    )


def create_deterministic_answer(dataframe, missing_codes=None):
    lines = ["### 운영데이터 확인 결과"]

    for _, row in dataframe.iterrows():
        expected_completion_date = format_date(
            row["expected_completion_date"]
        )
        due_date = format_date(row["due_date"])

        lines.extend(
            [
                "",
                f"#### {row['item_code']} | {row['item_name']}",
                f"- 협력사: {row['supplier']}",
                (
                    f"- 현재재고 / 안전재고: "
                    f"{int(row['current_stock']):,}개 / "
                    f"{int(row['safety_stock']):,}개"
                ),
                f"- 생산완료율: {float(row['completion_rate']):.1f}%",
                f"- 예상 생산완료일: {expected_completion_date}",
                f"- 고객 납기일: {due_date}",
                f"- 위험등급: **{row['risk_grade']}**",
                "- 판단 근거:",
            ]
        )

        reasons = row["risk_reasons"]

        if reasons:
            for reason in reasons:
                lines.append(f"  - {reason}")
        else:
            lines.append("  - 위험 조건이 확인되지 않았습니다.")

        lines.append("- 권장 대응안:")

        actions = row["recommended_actions"]

        if actions:
            for action in actions:
                lines.append(f"  - {action}")
        else:
            lines.append("  - 별도의 대응안이 없습니다.")

    if missing_codes:
        missing_text = ", ".join(missing_codes)
        lines.extend(
            [
                "",
                (
                    "다음 품목은 업로드된 CSV에서 "
                    f"확인할 수 없습니다: {missing_text}"
                ),
            ]
        )

    return "\n".join(lines)


def answer_from_structured_data(
    question,
    dataframe,
    *,
    search_method,
    query_type,
    requested_codes=None,
    missing_codes=None,
):
    selected_dataframe = dataframe.copy()
    limited = False

    if len(selected_dataframe) > MAX_ROWS_FOR_LLM:
        grade_order = pd.Categorical(
            selected_dataframe["risk_grade"],
            categories=["위험", "주의", "정상"],
            ordered=True,
        )

        selected_dataframe = (
            selected_dataframe
            .assign(_grade_order=grade_order)
            .sort_values("_grade_order")
            .drop(columns=["_grade_order"])
            .head(MAX_ROWS_FOR_LLM)
        )

        limited = True

    structured_context = build_structured_context(
        selected_dataframe
    )

    if missing_codes:
        missing_text = ", ".join(missing_codes)
    else:
        missing_text = "없음"

    prompt = f"""
당신은 와이어 하네스 공급망 생산관리자를 지원하는 AI입니다.

아래 내용은 CSV 운영데이터를 Python 규칙으로 계산한 확정 결과입니다.
반드시 제공된 계산 결과만 사용하세요.

[중요 규칙]
1. 위험등급을 임의로 다시 계산하거나 변경하지 마세요.
2. 현재재고, 안전재고, 날짜, 완료율을 추측하지 마세요.
3. 사용자가 여러 품목 또는 전체 품목을 요청하면 선택된 품목을 빠뜨리지 마세요.
4. 질문에서 요구한 항목을 먼저 답하고, 필요한 경우 판단 근거와 대응안을 이어서 설명하세요.
5. 데이터에 없는 품목은 확인할 수 없다고 명확히 작성하세요.
6. 답변은 한국어로 작성하세요.
7. 위험등급은 Python 규칙 계산 결과임을 유지하세요.
8. 불필요하게 긴 서론은 작성하지 마세요.

[사용자 질문]
{question}

[Python 계산 결과]
{structured_context}

[CSV에서 확인되지 않은 요청 품목]
{missing_text}

위 내용을 바탕으로 생산관리자가 바로 이해할 수 있는 답변을 작성하세요.
"""

    llm_used = True

    try:
        llm = get_structured_data_llm()
        response = llm.invoke(prompt)
        answer_text = extract_response_text(response)

        if not answer_text:
            raise ValueError(
                "Gemini 응답에서 표시할 텍스트를 찾지 못했습니다."
            )
    except Exception:
        llm_used = False
        answer_text = create_deterministic_answer(
            selected_dataframe,
            missing_codes=missing_codes,
        )

    reference_dates = sorted(
        {
            format_date(value)
            for value in selected_dataframe["base_date"].tolist()
        }
    )

    if requested_codes:
        evidence_item_codes = requested_codes
    else:
        evidence_item_codes = (
            selected_dataframe["item_code"]
            .astype(str)
            .tolist()
        )

    evidence = {
        "source_type": "CSV 운영데이터",
        "search_method": search_method,
        "query_type": query_type,
        "item_codes": evidence_item_codes,
        "missing_codes": missing_codes or [],
        "row_count": len(selected_dataframe),
        "reference_date": ", ".join(reference_dates),
        "risk_rule": "Python 규칙 계산",
        "llm_used": llm_used,
        "limited": limited,
    }

    return {
        "answer": answer_text,
        "evidence": evidence,
    }


def create_missing_item_result(requested_codes):
    code_text = ", ".join(requested_codes)

    return {
        "answer": (
            "업로드된 CSV 운영데이터에서 "
            f"{code_text} 품목을 확인할 수 없습니다."
        ),
        "evidence": {
            "source_type": "CSV 운영데이터",
            "search_method": "품목코드 정확 일치",
            "query_type": "item_code",
            "item_codes": requested_codes,
            "missing_codes": requested_codes,
            "row_count": 0,
            "risk_rule": "Python 규칙 계산",
            "llm_used": False,
        },
    }


def answer_from_pdf_rag(question, rag_chain):
    response = rag_chain.invoke(question)

    if isinstance(response, dict):
        raw_answer = response.get("answer", response)
        answer_text = extract_response_text(raw_answer)
        evidence = response.get("evidence", {})

        if not answer_text:
            answer_text = str(raw_answer)

        if not evidence:
            evidence = {
                "source_type": "PDF 운영자료",
                "search_method": "PDF RAG 검색",
                "query_type": "document_rag",
            }

        return {
            "answer": answer_text,
            "evidence": evidence,
        }

    answer_text = extract_response_text(response)

    if not answer_text:
        answer_text = str(response)

    return {
        "answer": answer_text,
        "evidence": {
            "source_type": "PDF 운영자료",
            "search_method": "PDF RAG 검색",
            "query_type": "document_rag",
        },
    }


def answer_question(
    question,
    supply_chain_dataframe=None,
    rag_chain=None,
):
    dataframe_ready = (
        supply_chain_dataframe is not None
        and not supply_chain_dataframe.empty
    )

    item_codes = extract_item_codes(question)

    if dataframe_ready and item_codes:
        available_codes = set(
            supply_chain_dataframe["item_code"].astype(str)
        )

        found_codes = [
            code
            for code in item_codes
            if code in available_codes
        ]

        missing_codes = [
            code
            for code in item_codes
            if code not in available_codes
        ]

        if not found_codes:
            return create_missing_item_result(item_codes)

        matched_dataframe = supply_chain_dataframe[
            supply_chain_dataframe["item_code"].isin(found_codes)
        ].copy()

        return answer_from_structured_data(
            question,
            matched_dataframe,
            search_method="CSV 품목코드 정확 일치",
            query_type="item_code",
            requested_codes=item_codes,
            missing_codes=missing_codes,
        )

    requested_grade = extract_requested_grade(question)

    if dataframe_ready and requested_grade is not None:
        matched_dataframe = supply_chain_dataframe[
            supply_chain_dataframe["risk_grade"]
            == requested_grade
        ].copy()

        if matched_dataframe.empty:
            return {
                "answer": (
                    "현재 CSV 운영데이터에서 "
                    f"위험등급이 {requested_grade}인 "
                    "품목은 확인되지 않았습니다."
                ),
                "evidence": {
                    "source_type": "CSV 운영데이터",
                    "search_method": "Python 위험등급 필터",
                    "query_type": "risk_grade",
                    "item_codes": [],
                    "row_count": 0,
                    "risk_rule": "Python 규칙 계산",
                    "llm_used": False,
                },
            }

        return answer_from_structured_data(
            question,
            matched_dataframe,
            search_method="Python 위험등급 필터",
            query_type="risk_grade",
        )

    if dataframe_ready:
        suppliers = extract_suppliers(
            question,
            supply_chain_dataframe,
        )
        csv_question = is_csv_operation_question(question)

        if suppliers or csv_question:
            matched_dataframe = supply_chain_dataframe.copy()

            if suppliers:
                matched_dataframe = matched_dataframe[
                    matched_dataframe["supplier"].isin(suppliers)
                ]

            if matched_dataframe.empty:
                return {
                    "answer": (
                        "요청한 조건에 해당하는 "
                        "운영데이터를 확인할 수 없습니다."
                    ),
                    "evidence": {
                        "source_type": "CSV 운영데이터",
                        "search_method": "CSV 조건 검색",
                        "query_type": "operation_data",
                        "item_codes": [],
                        "row_count": 0,
                        "risk_rule": "Python 규칙 계산",
                        "llm_used": False,
                    },
                }

            if suppliers:
                search_method = "CSV 협력사 조건 검색"
            else:
                search_method = "CSV 운영데이터 검색"

            return answer_from_structured_data(
                question,
                matched_dataframe,
                search_method=search_method,
                query_type="operation_data",
            )

    if rag_chain is not None:
        return answer_from_pdf_rag(
            question,
            rag_chain,
        )

    if dataframe_ready:
        return {
            "answer": (
                "현재 질문은 CSV 운영데이터만으로 "
                "답변하기 어렵습니다. 관련 업무자료 PDF를 "
                "업로드한 뒤 다시 질문해 주세요."
            ),
            "evidence": {
                "source_type": "CSV 운영데이터",
                "search_method": "질문 유형 확인",
                "query_type": "unsupported",
                "item_codes": [],
                "row_count": 0,
                "risk_rule": "Python 규칙 계산",
                "llm_used": False,
            },
        }

    return {
        "answer": (
            "답변에 사용할 운영데이터가 없습니다. "
            "CSV 또는 PDF를 먼저 준비해 주세요."
        ),
        "evidence": {
            "source_type": "없음",
            "search_method": "데이터 준비 확인",
            "query_type": "no_data",
            "item_codes": [],
            "row_count": 0,
            "llm_used": False,
        },
    }
