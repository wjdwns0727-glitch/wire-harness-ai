import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from config import SETTINGS, ensure_google_api_key
from logging_service import log_event
from query_utils import (
    extract_item_codes,
    extract_requested_grade,
)


# 일반 FAISS 유사도 검색에서 사용하는 최소 관련도 기준
#
# 2026-08-13 비교 실험:
# - 관련 질문 6개 최소 점수: 0.5821
# - 무관 질문 6개 최대 점수: 0.4446
# - threshold 0.50에서 TP=6, TN=6, FP=0, FN=0
# - Accuracy / Precision / Recall / F1 = 1.000
#
# 따라서 관련 질문을 유지하면서 무관 질문을 차단할 수 있는
# 실험적 기준으로 0.50을 채택함.
# 품목코드/위험등급 정확 조회에는 이 값을 사용하지 않음.
MIN_RELEVANCE_SCORE = 0.50


def format_documents(documents):
    """
    검색된 문서 조각을 페이지 정보와 함께
    하나의 문자열로 합칩니다.
    """

    formatted_documents = []

    sorted_documents = sorted(
        documents,
        key=lambda document: document.metadata.get(
            "page",
            9999,
        ),
    )

    for index, document in enumerate(
        sorted_documents,
        start=1,
    ):
        page_number = document.metadata.get("page")

        if isinstance(page_number, int):
            page_label = page_number + 1
        else:
            page_label = "확인 불가"

        formatted_documents.append(
            f"""
[검색 문서 {index}]
PDF 페이지: {page_label}

{document.page_content.strip()}
""".strip()
        )

    return "\n\n--------------------\n\n".join(
        formatted_documents
    )


def create_not_found_response(item_codes=None):
    """
    문서에 품목이나 근거가 없을 때
    LLM을 호출하지 않고 바로 반환하는 답변입니다.
    """

    if item_codes:
        codes_text = ", ".join(item_codes)

        return f"""
## 확인 결과
제공된 문서에서 {codes_text} 품목을 확인할 수 없습니다.

## 판단 근거
업로드된 공급망 운영자료에 해당 품목코드가 존재하지 않습니다.

## 대응안
입력한 품목코드가 정확한지 확인하거나
관련 운영자료를 추가로 제공해 주세요.
""".strip()

    return """
## 확인 결과
제공된 문서에서 질문과 관련된 정보를 확인할 수 없습니다.

## 판단 근거
검색된 문서에서 충분한 근거를 찾지 못했습니다.

## 대응안
질문에 품목코드나 조회하려는 항목을
조금 더 구체적으로 입력해 주세요.
""".strip()


def find_documents_by_item_codes(
    split_documents,
    item_codes,
):
    """
    질문의 품목코드가 실제 문서에 존재하는지 확인하고,
    해당 품목이 있는 PDF 페이지의 모든 청크를 반환합니다.
    """

    code_to_pages = {}

    for item_code in item_codes:
        matching_pages = set()

        for document in split_documents:
            document_text = (
                document.page_content.upper()
            )

            if item_code in document_text:
                page_number = document.metadata.get(
                    "page"
                )

                if isinstance(page_number, int):
                    matching_pages.add(
                        page_number
                    )

        if matching_pages:
            code_to_pages[
                item_code
            ] = matching_pages

    found_codes = sorted(
        code_to_pages.keys()
    )

    missing_codes = sorted(
        set(item_codes) - set(found_codes)
    )

    selected_pages = set()

    for pages in code_to_pages.values():
        selected_pages.update(pages)

    selected_documents = [
        document
        for document in split_documents
        if document.metadata.get("page")
        in selected_pages
    ]

    return (
        selected_documents,
        found_codes,
        missing_codes,
    )


def find_documents_by_grade(
    split_documents,
    grade,
):
    """
    유사도 순위가 아니라 문서에 적힌
    '위험등급: 위험·주의·정상' 필드로
    대상 페이지를 직접 선별합니다.
    """

    grade_pattern = re.compile(
        rf"위험등급\s*:\s*{re.escape(grade)}"
    )

    selected_pages = set()

    for document in split_documents:
        if grade_pattern.search(
            document.page_content
        ):
            page_number = document.metadata.get(
                "page"
            )

            if isinstance(page_number, int):
                selected_pages.add(
                    page_number
                )

    selected_documents = [
        document
        for document in split_documents
        if document.metadata.get("page")
        in selected_pages
    ]

    return selected_documents


def create_rag_chain(pdf_path):
    """
    업로드된 PDF로 FAISS 저장소를 만들고,
    품목코드·위험등급·유사도 검색을 결합한
    RAG 체인을 반환합니다.
    """

    # API 키 검증은 모듈 import 시점이 아니라
    # 실제 PDF 색인 생성 시점에 수행
    ensure_google_api_key()

    # -----------------------------------------------------
    # 1단계: PDF 문서 불러오기
    # -----------------------------------------------------
    loader = PyMuPDFLoader(pdf_path)

    documents = loader.load()

    if not documents:
        raise ValueError(
            "PDF에서 문서를 불러오지 못했습니다. "
            "PDF 파일의 내용을 확인하세요."
        )

    # -----------------------------------------------------
    # 2단계: 긴 문서를 작은 조각으로 분할
    # -----------------------------------------------------
    text_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=100,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                " ",
                "",
            ],
        )
    )

    split_documents = (
        text_splitter.split_documents(
            documents
        )
    )

    if not split_documents:
        raise ValueError(
            "PDF에서 검색 가능한 문서 조각을 "
            "만들지 못했습니다."
        )

    # -----------------------------------------------------
    # 3단계: Gemini Embedding 생성
    # -----------------------------------------------------
    embeddings = (
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001"
        )
    )

    # -----------------------------------------------------
    # 4단계: FAISS Vector Store 생성
    # -----------------------------------------------------
    vectorstore = FAISS.from_documents(
        documents=split_documents,
        embedding=embeddings,
    )

    search_k = min(
        8,
        len(split_documents),
    )

    # -----------------------------------------------------
    # 5단계: 공급망 운영지원용 Prompt
    # -----------------------------------------------------
    template = """
# 역할
당신은 와이어 하네스 공급망 운영지원 AI입니다.
생산관리자가 재고, 생산, 입고 및 납기 상태를
빠르게 확인할 수 있도록 지원합니다.

# 가장 중요한 답변 원칙
- 아래 참고 문서에 적힌 정보만 사용하세요.
- 문서에 없는 업체, 품목, 수량, 날짜를 추측하지 마세요.
- 숫자와 날짜는 문서에 적힌 값을 그대로 사용하세요.
- 문서에 없는 대응안을 임의로 만들지 마세요.
- 확인할 수 없는 정보는
  "제공된 문서에서 확인할 수 없습니다."라고 답하세요.

# 위험등급 처리 원칙
- 위험등급은 참고 문서에 적힌 값을 그대로 사용하세요.
- 재고량이나 날짜를 바탕으로 위험등급을 새로 판단하거나
  기존 위험등급을 변경하지 마세요.
- 참고 문서에 "위험등급: 위험"이라고 적힌 품목만
  위험 품목으로 분류하세요.
- "위험등급: 주의"인 품목을 위험 품목에 포함하지 마세요.
- "위험등급: 정상"인 품목을 위험 품목에 포함하지 마세요.
- 위험등급과 판단 근거가 다르게 보이더라도
  문서에 명시된 위험등급을 우선하세요.

# 복수 품목 조회 원칙
- 사용자가 여러 품목 또는 모든 품목을 요청하면
  조건에 정확히 일치하는 품목을 빠짐없이 제시하세요.
- 조건에 맞지 않는 품목은 답변에 포함하지 마세요.
- 품목코드, 품목명, 위험등급, 판단 근거와
  권장 대응안을 품목별로 구분하세요.
- 같은 품목을 중복해서 작성하지 마세요.

# 답변 형식 예시
다음 예시는 출력 형식만 보여주기 위한 가상 예시입니다.
예시의 품목과 수치는 실제 답변에 사용하지 마세요.

Q: SAMPLE-001의 상태와 대응안을 알려줘.

A:
## 확인 결과
SAMPLE-001의 위험등급은 위험입니다.

## 판단 근거
- 참고 문서에 위험등급이 위험으로 기재되어 있습니다.
- 참고 문서에 적힌 재고 및 납기 근거를 작성합니다.

## 대응안
- 참고 문서에 적힌 권장 대응안을 작성합니다.

# 참고 문서
{context}

# 사용자 질문
{question}

# 출력 형식
## 확인 결과
질문에 대한 핵심 결과를 먼저 작성하세요.

## 판단 근거
참고 문서에 적힌 품목코드, 품목명, 위험등급,
재고량, 날짜 및 판단 근거를 품목별로 작성하세요.

## 대응안
참고 문서에 적힌 권장 대응안을
품목별로 작성하세요.

문서에 대응안이 없으면
"제공된 문서에서 대응안을 확인할 수 없습니다."라고 작성하세요.
"""

    prompt = ChatPromptTemplate.from_template(
        template
    )

    # -----------------------------------------------------
    # 6단계: Gemini 답변 생성 모델
    # -----------------------------------------------------
    llm = ChatGoogleGenerativeAI(
        model=SETTINGS.gemini_model,
        max_retries=2,
    )

    answer_chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    def answer_question(question):
        """
        질문 유형에 따라 검색 방식을 선택합니다.

        1. 품목코드 질문
           → 품목코드 정확 일치

        2. 위험등급 질문
           → 위험등급 필드 정확 일치

        3. 일반 질문
           → FAISS 유사도 검색
        """

        question = str(
            question
        ).strip()

        if not question:
            return create_not_found_response()

        # =================================================
        # 1. 품목코드가 있는 질문
        # =================================================
        item_codes = extract_item_codes(
            question
        )

        if item_codes:
            (
                selected_documents,
                found_codes,
                missing_codes,
            ) = find_documents_by_item_codes(
                split_documents,
                item_codes,
            )

            selected_pages = sorted(
                {
                    document.metadata.get(
                        "page"
                    ) + 1
                    for document
                    in selected_documents
                    if isinstance(
                        document.metadata.get(
                            "page"
                        ),
                        int,
                    )
                }
            )

            log_event(
                "rag_search",
                status="success",
                search_method=(
                    "pdf_item_code_exact"
                ),
                query_type="item_code",
                question_length=len(
                    question
                ),
                item_codes=item_codes,
                found_item_codes=(
                    found_codes
                ),
                missing_item_codes=(
                    missing_codes
                ),
                selected_pages=(
                    selected_pages
                ),
                document_count=len(
                    selected_documents
                ),
            )

            # 존재하지 않는 품목은
            # LLM 호출 전에 차단
            if missing_codes:
                log_event(
                    "rag_guardrail_blocked",
                    status="blocked",
                    reason=(
                        "item_code_not_found"
                    ),
                    query_type="item_code",
                    item_codes=(
                        missing_codes
                    ),
                    llm_used=False,
                )

                return (
                    create_not_found_response(
                        missing_codes
                    )
                )

            if not selected_documents:
                log_event(
                    "rag_guardrail_blocked",
                    status="blocked",
                    reason=(
                        "no_matching_document"
                    ),
                    query_type="item_code",
                    item_codes=item_codes,
                    llm_used=False,
                )

                return (
                    create_not_found_response(
                        item_codes
                    )
                )

            context = format_documents(
                selected_documents
            )

            return answer_chain.invoke(
                {
                    "context": context,
                    "question": question,
                }
            )

        # =================================================
        # 2. 위험등급 조건 질문
        # =================================================
        requested_grade = (
            extract_requested_grade(
                question
            )
        )

        if requested_grade:
            selected_documents = (
                find_documents_by_grade(
                    split_documents,
                    requested_grade,
                )
            )

            selected_pages = sorted(
                {
                    document.metadata.get(
                        "page",
                        0,
                    ) + 1
                    for document
                    in selected_documents
                    if isinstance(
                        document.metadata.get(
                            "page"
                        ),
                        int,
                    )
                }
            )

            log_event(
                "rag_search",
                status="success",
                search_method=(
                    "pdf_grade_exact"
                ),
                query_type="risk_grade",
                question_length=len(
                    question
                ),
                requested_grade=(
                    requested_grade
                ),
                selected_pages=(
                    selected_pages
                ),
                document_count=len(
                    selected_documents
                ),
            )

            if not selected_documents:
                log_event(
                    "rag_guardrail_blocked",
                    status="blocked",
                    reason="grade_not_found",
                    query_type="risk_grade",
                    requested_grade=(
                        requested_grade
                    ),
                    llm_used=False,
                )

                return (
                    create_not_found_response()
                )

            context = format_documents(
                selected_documents
            )

            return answer_chain.invoke(
                {
                    "context": context,
                    "question": question,
                }
            )

        # =================================================
        # 3. 일반 질문
        #    FAISS 유사도 검색 + 최소 관련도 확인
        # =================================================
        results = (
            vectorstore
            .similarity_search_with_relevance_scores(
                query=question,
                k=search_k,
            )
        )

        relevance_results = []

        for (
            index,
            (document, score),
        ) in enumerate(
            results,
            start=1,
        ):
            page_number = (
                document.metadata.get(
                    "page"
                )
            )

            if isinstance(
                page_number,
                int,
            ):
                page_label = (
                    page_number + 1
                )
            else:
                page_label = (
                    "확인 불가"
                )

            relevance_results.append(
                {
                    "rank": index,
                    "score": round(
                        float(score),
                        4,
                    ),
                    "page": page_label,
                }
            )

        if results:
            highest_score = float(
                results[0][1]
            )
        else:
            highest_score = None

        log_event(
            "rag_search",
            status="success",
            search_method=(
                "pdf_similarity"
            ),
            query_type="general",
            question_length=len(
                question
            ),
            result_count=len(
                results
            ),
            highest_score=(
                round(
                    highest_score,
                    4,
                )
                if highest_score
                is not None
                else None
            ),
            minimum_relevance_score=(
                MIN_RELEVANCE_SCORE
            ),
            relevance_results=(
                relevance_results
            ),
        )

        if not results:
            log_event(
                "rag_guardrail_blocked",
                status="blocked",
                reason=(
                    "no_similarity_results"
                ),
                query_type="general",
                llm_used=False,
            )

            return (
                create_not_found_response()
            )

        if (
            highest_score
            < MIN_RELEVANCE_SCORE
        ):
            log_event(
                "rag_guardrail_blocked",
                status="blocked",
                reason=(
                    "below_relevance_threshold"
                ),
                query_type="general",
                highest_score=round(
                    highest_score,
                    4,
                ),
                minimum_relevance_score=(
                    MIN_RELEVANCE_SCORE
                ),
                llm_used=False,
            )

            return (
                create_not_found_response()
            )

        selected_documents = [
            document
            for document, score
            in results
        ]

        context = format_documents(
            selected_documents
        )

        return answer_chain.invoke(
            {
                "context": context,
                "question": question,
            }
        )

    # app.py에서는 기존과 동일하게
    # rag_chain.invoke(question)으로 사용
    return RunnableLambda(
        answer_question
    )