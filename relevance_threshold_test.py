import sys
from pathlib import Path

import pandas as pd

from langchain_community.document_loaders import (
    PyMuPDFLoader,
)
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.vectorstores import FAISS

from config import ensure_google_api_key


# =========================================================
# 실험 조건
# =========================================================

CHUNK_SIZE = 400
CHUNK_OVERLAP = 100
SEARCH_K = 8

THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
]


# =========================================================
# 실험 질문
#
# True:
#   해당 PDF 운영자료와 관련된 질문
#
# False:
#   PDF와 관계없는 질문
#
# 주의:
#   품목코드(WH-202 등)나
#   "위험 품목" 같은 정확 조회 표현은 넣지 않습니다.
#
# 이유:
#   이번 실험 대상은
#   일반 FAISS 유사도 검색 경로이기 때문입니다.
# =========================================================

TEST_QUESTIONS = [
    {
        "question": (
            "현재재고와 안전재고 정보를 "
            "어떻게 확인할 수 있는지 알려줘."
        ),
        "expected_relevant": True,
    },
    {
        "question": (
            "재고소진일과 다음 입고예정일에 "
            "관한 정보를 알려줘."
        ),
        "expected_relevant": True,
    },
    {
        "question": (
            "생산 계획수량과 완료수량에 "
            "관한 정보를 확인해줘."
        ),
        "expected_relevant": True,
    },
    {
        "question": (
            "예상 생산완료일과 고객 납기일 "
            "정보를 설명해줘."
        ),
        "expected_relevant": True,
    },
    {
        "question": (
            "일평균 사용량과 재고 관련 "
            "정보를 알려줘."
        ),
        "expected_relevant": True,
    },
    {
        "question": (
            "이 공급망 운영자료에는 "
            "어떤 정보가 기록되어 있는지 알려줘."
        ),
        "expected_relevant": True,
    },

    # -----------------------------------------------------
    # 문서와 관계없는 질문
    # -----------------------------------------------------
    {
        "question": (
            "오늘 서울의 날씨를 알려줘."
        ),
        "expected_relevant": False,
    },
    {
        "question": (
            "파이썬에서 리스트와 튜플의 "
            "차이를 설명해줘."
        ),
        "expected_relevant": False,
    },
    {
        "question": (
            "삼각형의 넓이를 구하는 "
            "공식을 알려줘."
        ),
        "expected_relevant": False,
    },
    {
        "question": (
            "이번 주말에 볼 만한 "
            "영화를 추천해줘."
        ),
        "expected_relevant": False,
    },
    {
        "question": (
            "축구 경기에서 오프사이드가 "
            "무엇인지 설명해줘."
        ),
        "expected_relevant": False,
    },
    {
        "question": (
            "일본 여행지 세 곳을 "
            "추천해줘."
        ),
        "expected_relevant": False,
    },
]


def load_vectorstore(pdf_path):
    """
    현재 rag_module.py와 동일한 조건으로
    PDF를 분할하고 FAISS Vector Store를 생성합니다.
    """

    print()
    print("=" * 70)
    print("1. PDF 로딩")
    print("=" * 70)

    loader = PyMuPDFLoader(
        str(pdf_path)
    )

    documents = loader.load()

    if not documents:
        raise ValueError(
            "PDF에서 문서를 불러오지 못했습니다."
        )

    print(
        f"PDF 페이지 수: {len(documents)}"
    )

    print()
    print("=" * 70)
    print("2. 문서 Chunking")
    print("=" * 70)

    text_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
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
            "검색 가능한 청크를 만들지 못했습니다."
        )

    print(
        f"chunk_size: {CHUNK_SIZE}"
    )
    print(
        f"chunk_overlap: {CHUNK_OVERLAP}"
    )
    print(
        f"생성된 청크 수: {len(split_documents)}"
    )

    print()
    print("=" * 70)
    print("3. Embedding + FAISS 생성")
    print("=" * 70)

    embeddings = (
        GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001"
        )
    )

    vectorstore = FAISS.from_documents(
        documents=split_documents,
        embedding=embeddings,
    )

    print("FAISS 생성 완료")

    return vectorstore


def run_question_test(
    vectorstore,
):
    """
    각 질문의 최고 관련도 점수를 측정합니다.
    """

    print()
    print("=" * 70)
    print("4. 질문별 관련도 측정")
    print("=" * 70)

    rows = []

    for index, test_case in enumerate(
        TEST_QUESTIONS,
        start=1,
    ):
        question = test_case[
            "question"
        ]

        expected_relevant = test_case[
            "expected_relevant"
        ]

        results = (
            vectorstore
            .similarity_search_with_relevance_scores(
                query=question,
                k=SEARCH_K,
            )
        )

        if results:
            top_document = results[0][0]

            top_score = float(
                results[0][1]
            )

            page = (
                top_document
                .metadata
                .get("page")
            )

            if isinstance(
                page,
                int,
            ):
                page = page + 1
            else:
                page = None

            preview = (
                top_document
                .page_content
                .replace("\n", " ")
                .strip()[:80]
            )

        else:
            top_score = 0.0
            page = None
            preview = ""

        row = {
            "번호": index,
            "질문": question,
            "실제관련여부": (
                "관련"
                if expected_relevant
                else "무관"
            ),
            "최고관련도": round(
                top_score,
                4,
            ),
            "최고문서페이지": page,
            "최고문서미리보기": preview,
        }

        for threshold in THRESHOLDS:
            column_name = (
                f"{threshold:.2f}_판정"
            )

            row[column_name] = (
                "통과"
                if top_score >= threshold
                else "차단"
            )

        rows.append(row)

        label = (
            "관련"
            if expected_relevant
            else "무관"
        )

        print(
            f"{index:02d}. "
            f"[{label}] "
            f"score={top_score:.4f}"
        )

        print(
            f"    {question}"
        )

    return pd.DataFrame(rows)


def calculate_metrics(
    question_df,
):
    """
    각 임계값별 TP / TN / FP / FN과
    정확도·정밀도·재현율·F1을 계산합니다.
    """

    summary_rows = []

    for threshold in THRESHOLDS:

        tp = 0
        tn = 0
        fp = 0
        fn = 0

        for test_case, (_, row) in zip(
            TEST_QUESTIONS,
            question_df.iterrows(),
        ):
            expected = test_case[
                "expected_relevant"
            ]

            predicted = (
                float(
                    row["최고관련도"]
                )
                >= threshold
            )

            if expected and predicted:
                tp += 1

            elif (
                not expected
                and not predicted
            ):
                tn += 1

            elif (
                not expected
                and predicted
            ):
                fp += 1

            elif (
                expected
                and not predicted
            ):
                fn += 1

        total = (
            tp + tn + fp + fn
        )

        accuracy = (
            (tp + tn) / total
            if total
            else 0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp)
            else 0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn)
            else 0
        )

        if (
            precision + recall
        ):
            f1 = (
                2
                * precision
                * recall
                / (
                    precision
                    + recall
                )
            )
        else:
            f1 = 0

        summary_rows.append(
            {
                "임계값": threshold,
                "TP_관련통과": tp,
                "TN_무관차단": tn,
                "FP_무관통과": fp,
                "FN_관련차단": fn,
                "정확도": round(
                    accuracy,
                    3,
                ),
                "정밀도": round(
                    precision,
                    3,
                ),
                "재현율": round(
                    recall,
                    3,
                ),
                "F1": round(
                    f1,
                    3,
                ),
            }
        )

    return pd.DataFrame(
        summary_rows
    )


def analyze_score_distribution(
    question_df,
):
    """
    관련 질문과 무관 질문의 점수 분포를 비교합니다.
    """

    relevant_scores = (
        question_df[
            question_df[
                "실제관련여부"
            ] == "관련"
        ]["최고관련도"]
        .astype(float)
        .tolist()
    )

    unrelated_scores = (
        question_df[
            question_df[
                "실제관련여부"
            ] == "무관"
        ]["최고관련도"]
        .astype(float)
        .tolist()
    )

    relevant_min = min(
        relevant_scores
    )

    relevant_avg = sum(
        relevant_scores
    ) / len(
        relevant_scores
    )

    unrelated_max = max(
        unrelated_scores
    )

    unrelated_avg = sum(
        unrelated_scores
    ) / len(
        unrelated_scores
    )

    print()
    print("=" * 70)
    print("6. 점수 분포 분석")
    print("=" * 70)

    print(
        "관련 질문 최소 점수: "
        f"{relevant_min:.4f}"
    )

    print(
        "관련 질문 평균 점수: "
        f"{relevant_avg:.4f}"
    )

    print(
        "무관 질문 최대 점수: "
        f"{unrelated_max:.4f}"
    )

    print(
        "무관 질문 평균 점수: "
        f"{unrelated_avg:.4f}"
    )

    print()

    if (
        unrelated_max
        < relevant_min
    ):
        print(
            "관련 질문과 무관 질문의 "
            "점수가 완전히 분리되었습니다."
        )

        print(
            "가능한 임계값 구간:"
        )

        print(
            f"{unrelated_max:.4f} "
            f"< threshold <= "
            f"{relevant_min:.4f}"
        )

    else:
        print(
            "관련 질문과 무관 질문의 "
            "점수 구간이 일부 겹칩니다."
        )

        print(
            "따라서 FP(무관 질문 통과)와 "
            "FN(관련 질문 차단)의 "
            "균형을 비교해야 합니다."
        )


def main():
    """
    Threshold 비교 실험 실행
    """

    print()
    print("=" * 70)
    print(
        "RAG MIN_RELEVANCE_SCORE "
        "비교 실험"
    )
    print("=" * 70)

    if len(
        sys.argv
    ) < 2:
        print()
        print(
            "PDF 파일 경로를 입력해야 합니다."
        )
        print()
        print(
            "예시:"
        )
        print(
            'python relevance_threshold_test.py '
            '"와이어_하네스_RAG전용_운영데이터.pdf"'
        )
        return

    pdf_path = Path(
        sys.argv[1]
    ).expanduser().resolve()

    if not pdf_path.exists():
        print()
        print(
            f"PDF를 찾을 수 없습니다:"
        )
        print(
            pdf_path
        )
        return

    if (
        pdf_path.suffix.lower()
        != ".pdf"
    ):
        print(
            "PDF 파일만 사용할 수 있습니다."
        )
        return

    # API Key 확인
    ensure_google_api_key()

    vectorstore = (
        load_vectorstore(
            pdf_path
        )
    )

    question_df = (
        run_question_test(
            vectorstore
        )
    )

    summary_df = (
        calculate_metrics(
            question_df
        )
    )

    print()
    print("=" * 70)
    print("5. 임계값별 성능 비교")
    print("=" * 70)

    print(
        summary_df.to_string(
            index=False
        )
    )

    analyze_score_distribution(
        question_df
    )

    # -----------------------------------------------------
    # 결과 저장
    # -----------------------------------------------------
    question_output = (
        Path(
            "relevance_threshold_"
            "question_results.csv"
        )
    )

    summary_output = (
        Path(
            "relevance_threshold_"
            "summary.csv"
        )
    )

    question_df.to_csv(
        question_output,
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        summary_output,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 70)
    print("7. 결과 파일 저장")
    print("=" * 70)

    print(
        question_output.resolve()
    )

    print(
        summary_output.resolve()
    )

    print()
    print(
        "실험 완료"
    )


if __name__ == "__main__":
    main()