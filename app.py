import os
import tempfile
from pathlib import Path

import streamlit as st

from agent_service import answer_question
from dashboard import render_dashboard
from data_service import (
    calculate_file_hash,
    validate_and_load_csv,
)
from rag_module import create_rag_chain
from risk_engine import evaluate_dataframe


st.set_page_config(
    page_title="와이어 하네스 공급망 운영지원 AI",
    page_icon="🔗",
    layout="wide",
)


SAMPLE_CSV_PATH = Path("data/sample_supply_chain.csv")
MAX_PDF_SIZE = 10 * 1024 * 1024


def get_error_message(error, stage):
    error_text = str(error)

    if "RESOURCE_EXHAUSTED" in error_text or "429" in error_text:
        return (
            "Gemini API의 요청 한도를 초과했습니다. "
            "잠시 후 다시 시도해 주세요."
        )

    if "GOOGLE_API_KEY" in error_text or "API key" in error_text:
        return (
            "Gemini API 키가 설정되지 않았거나 올바르지 않습니다. "
            ".env 파일의 GOOGLE_API_KEY를 확인해 주세요."
        )

    if stage == "indexing":
        return (
            "PDF 분석 및 검색 인덱스 생성 중 "
            "오류가 발생했습니다."
        )

    if stage == "answer":
        return "답변을 생성하는 중 오류가 발생했습니다."

    return "처리 중 오류가 발생했습니다."


def render_evidence(evidence):
    if not evidence:
        return

    source_type = evidence.get("source_type", "확인 불가")
    search_method = evidence.get("search_method", "확인 불가")
    query_type = evidence.get("query_type")
    item_codes = evidence.get("item_codes", [])
    missing_codes = evidence.get("missing_codes", [])
    row_count = evidence.get("row_count")
    reference_date = evidence.get("reference_date")
    pdf_pages = evidence.get("pdf_pages", [])
    risk_rule = evidence.get("risk_rule")
    llm_used = evidence.get("llm_used")
    limited = evidence.get("limited", False)

    with st.expander("답변 근거 확인"):
        st.write(f"**데이터 출처:** {source_type}")
        st.write(f"**검색 방식:** {search_method}")

        if query_type:
            st.write(f"**질문 유형:** {query_type}")

        if item_codes:
            item_code_text = ", ".join(item_codes)
            st.write(f"**대상 품목:** {item_code_text}")

        if missing_codes:
            missing_code_text = ", ".join(missing_codes)
            st.write(
                f"**확인되지 않은 품목:** {missing_code_text}"
            )

        if row_count is not None:
            st.write(f"**사용 데이터 수:** {row_count}개 품목")

        if reference_date:
            st.write(f"**데이터 기준일:** {reference_date}")

        if pdf_pages:
            page_text = ", ".join(str(page) for page in pdf_pages)
            st.write(f"**근거 PDF 페이지:** {page_text}")

        if risk_rule:
            st.write(f"**위험 판단 방식:** {risk_rule}")

        if llm_used is True:
            st.write("**답변 작성:** Gemini 문장 정리")
        elif llm_used is False:
            st.write("**답변 작성:** Python 고정 응답")

        if limited:
            st.warning(
                "품목 수가 많아 위험도가 높은 "
                "30개 품목을 우선 사용했습니다."
            )


if "messages" not in st.session_state:
    st.session_state.messages = []

if "supply_chain_df" not in st.session_state:
    st.session_state.supply_chain_df = None

if "csv_file_hash" not in st.session_state:
    st.session_state.csv_file_hash = None

if "csv_source_label" not in st.session_state:
    st.session_state.csv_source_label = None

if "csv_file_name" not in st.session_state:
    st.session_state.csv_file_name = None

if "pdf_file_hash" not in st.session_state:
    st.session_state.pdf_file_hash = None

if "pdf_file_name" not in st.session_state:
    st.session_state.pdf_file_name = None


st.title("와이어 하네스 공급망 운영지원 AI")

st.caption(
    "CSV 기반 Python 위험 계산과 "
    "PDF 기반 RAG 검색을 결합한 운영지원 서비스"
)


with st.sidebar:
    st.header("데이터 설정")
    st.markdown("### 1. 운영데이터 CSV")

    csv_mode = st.radio(
        "CSV 사용 방법",
        options=[
            "샘플 데이터 사용",
            "내 CSV 업로드",
        ],
        index=0,
    )

    csv_bytes = None
    csv_file_name = None
    csv_source_label = None

    if csv_mode == "샘플 데이터 사용":
        try:
            csv_bytes = SAMPLE_CSV_PATH.read_bytes()
            csv_file_name = SAMPLE_CSV_PATH.name
            csv_source_label = "샘플 데이터"

            st.success("샘플 운영데이터를 사용합니다.")

        except FileNotFoundError:
            st.error(
                "data/sample_supply_chain.csv "
                "파일을 찾을 수 없습니다."
            )

    else:
        uploaded_csv = st.file_uploader(
            "운영데이터 CSV 업로드",
            type=["csv"],
            key="supply_chain_csv",
            help=(
                "최대 5MB, 최대 5,000개 품목까지 "
                "처리합니다."
            ),
        )

        if uploaded_csv is not None:
            csv_bytes = uploaded_csv.getvalue()
            csv_file_name = uploaded_csv.name
            csv_source_label = "사용자 업로드"
        else:
            st.info("분석할 CSV 파일을 업로드해 주세요.")

            if st.session_state.csv_source_label == "사용자 업로드":
                st.session_state.supply_chain_df = None
                st.session_state.csv_file_hash = None
                st.session_state.csv_source_label = None
                st.session_state.csv_file_name = None
                st.session_state.messages = []


if csv_bytes is not None:
    current_csv_hash = calculate_file_hash(csv_bytes)
    previous_csv_hash = st.session_state.csv_file_hash
    previous_source_label = st.session_state.csv_source_label
    previous_file_name = st.session_state.csv_file_name

    csv_changed = current_csv_hash != previous_csv_hash
    source_changed = (
        csv_source_label != previous_source_label
        or csv_file_name != previous_file_name
    )

    if csv_changed or source_changed:
        try:
            validated_dataframe = validate_and_load_csv(csv_bytes)
            evaluated_dataframe = evaluate_dataframe(
                validated_dataframe
            )

            st.session_state.supply_chain_df = evaluated_dataframe
            st.session_state.csv_file_hash = current_csv_hash
            st.session_state.csv_file_name = csv_file_name
            st.session_state.csv_source_label = csv_source_label
            st.session_state.messages = []

            st.toast(
                f"{csv_source_label} CSV 분석이 완료되었습니다."
            )

        except ValueError as error:
            st.session_state.supply_chain_df = None
            st.session_state.csv_file_hash = None
            st.session_state.csv_source_label = None
            st.session_state.csv_file_name = None
            st.session_state.messages = []

            st.error(f"CSV 검증 오류: {error}")


with st.sidebar:
    st.divider()
    st.markdown("### 2. RAG 운영자료 PDF")

    uploaded_pdf = st.file_uploader(
        "공급망 운영자료 PDF 업로드",
        type=["pdf"],
        key="rag_pdf",
        help="최대 10MB의 PDF를 업로드해 주세요.",
    )


if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_validation_error = None

    if len(pdf_bytes) > MAX_PDF_SIZE:
        pdf_validation_error = (
            "PDF는 최대 10MB까지 업로드할 수 있습니다."
        )
    elif not pdf_bytes.startswith(b"%PDF"):
        pdf_validation_error = "올바른 PDF 파일이 아닙니다."

    if pdf_validation_error:
        st.error(pdf_validation_error)
    else:
        current_pdf_hash = calculate_file_hash(pdf_bytes)
        previous_pdf_hash = st.session_state.pdf_file_hash

        if current_pdf_hash != previous_pdf_hash:
            st.session_state.pop("rag_chain", None)
            st.session_state.messages = []

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf",
                ) as temp_file:
                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                with st.spinner(
                    "PDF를 분석하고 검색 인덱스를 "
                    "생성하고 있습니다..."
                ):
                    rag_chain = create_rag_chain(temp_path)

                st.session_state.rag_chain = rag_chain
                st.session_state.pdf_file_hash = current_pdf_hash
                st.session_state.pdf_file_name = uploaded_pdf.name

                st.success(
                    "PDF 분석과 검색 인덱스 생성이 "
                    "완료되었습니다."
                )

            except Exception as error:
                st.session_state.pop("rag_chain", None)
                st.session_state.pdf_file_hash = None
                st.session_state.pdf_file_name = None

                error_message = get_error_message(
                    error,
                    stage="indexing",
                )
                st.error(error_message)

                with st.expander("오류 상세 내용"):
                    st.code(str(error))

            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

else:
    if st.session_state.pdf_file_hash is not None:
        st.session_state.pop("rag_chain", None)
        st.session_state.pdf_file_hash = None
        st.session_state.pdf_file_name = None
        st.session_state.messages = []


with st.sidebar:
    st.divider()
    st.markdown("### 현재 상태")

    if st.session_state.supply_chain_df is not None:
        dataframe = st.session_state.supply_chain_df
        source_label = st.session_state.get(
            "csv_source_label",
            "확인 불가",
        )
        file_name = st.session_state.get(
            "csv_file_name",
            "확인 불가",
        )

        st.success(f"CSV 준비 완료: {len(dataframe)}개 품목")
        st.write(f"**데이터 출처:** {source_label}")
        st.write(f"**파일명:** {file_name}")

        csv_hash = st.session_state.csv_file_hash
        if csv_hash:
            st.caption(f"파일 해시: {csv_hash[:12]}")
    else:
        st.warning("CSV 운영데이터가 준비되지 않았습니다.")

    if "rag_chain" in st.session_state:
        pdf_file_name = st.session_state.get(
            "pdf_file_name",
            "업로드 PDF",
        )
        st.success("PDF RAG 준비 완료")
        st.caption(pdf_file_name)
    else:
        st.info(
            "PDF는 일반 문서 질문에 필요할 때 "
            "업로드하면 됩니다."
        )


dashboard_tab, ai_tab = st.tabs(
    [
        "📊 운영 대시보드",
        "🤖 AI 운영지원",
    ]
)


with dashboard_tab:
    supply_chain_dataframe = st.session_state.supply_chain_df

    if supply_chain_dataframe is None:
        st.info(
            "사이드바에서 샘플 데이터를 선택하거나 "
            "CSV 파일을 업로드해 주세요."
        )
    else:
        current_source = st.session_state.get(
            "csv_source_label",
            "확인 불가",
        )
        current_file_name = st.session_state.get(
            "csv_file_name",
            "확인 불가",
        )

        st.info(
            f"현재 데이터: {current_source} / "
            f"{current_file_name}"
        )

        render_dashboard(supply_chain_dataframe)


with ai_tab:
    st.subheader("공급망 AI 운영지원")

    st.caption(
        "재고·생산·납기 질문은 CSV와 Python 계산 결과를 "
        "우선 사용하고, 일반 문서 질문은 PDF RAG를 사용합니다."
    )

    csv_ready = st.session_state.supply_chain_df is not None
    pdf_ready = "rag_chain" in st.session_state

    if csv_ready:
        st.success("CSV 운영데이터 질문 사용 가능")

    if pdf_ready:
        st.success("PDF 문서 질문 사용 가능")
    else:
        st.info(
            "PDF를 업로드하지 않아도 재고·생산·납기 질문은 "
            "CSV를 통해 사용할 수 있습니다."
        )

    if not csv_ready and not pdf_ready:
        st.warning(
            "답변에 사용할 CSV 또는 PDF를 먼저 준비해 주세요."
        )
    else:
        st.markdown("#### 질문 예시")

        st.code(
            "WH-202의 위험등급, 판단 근거와 대응안을 알려줘.\n\n"
            "위험등급이 위험인 품목과 대응안을 모두 알려줘.\n\n"
            "B사의 재고 및 납기 현황을 알려줘.\n\n"
            "WH-999의 현재재고와 납기일을 알려줘."
        )

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                render_evidence(message.get("evidence"))

        user_question = st.chat_input(
            "재고·생산·납기 또는 운영자료에 대해 질문해 주세요.",
            key="agent_question",
        )

        if user_question:
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": user_question,
                }
            )

            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                try:
                    with st.spinner(
                        "운영데이터를 확인하고 "
                        "답변을 생성하고 있습니다..."
                    ):
                        response = answer_question(
                            question=user_question,
                            supply_chain_dataframe=(
                                st.session_state.supply_chain_df
                            ),
                            rag_chain=st.session_state.get(
                                "rag_chain"
                            ),
                        )

                    answer_text = response.get(
                        "answer",
                        str(response),
                    )
                    evidence = response.get("evidence")

                    st.markdown(answer_text)
                    render_evidence(evidence)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "evidence": evidence,
                        }
                    )

                except Exception as error:
                    error_message = get_error_message(
                        error,
                        stage="answer",
                    )
                    st.error(error_message)

                    with st.expander("오류 상세 내용"):
                        st.code(str(error))
