import pandas as pd
import streamlit as st


def make_display_dataframe(dataframe):
    """
    사용자 화면에 표시할 데이터프레임을 만듭니다.

    원본 데이터프레임은 변경하지 않고,
    화면 표시용 열 이름과 날짜 형식을 정리합니다.
    """

    display_dataframe = dataframe.copy()

    # 판단 근거 목록을 읽기 쉬운 문자열로 변환
    display_dataframe["risk_reasons_text"] = (
        display_dataframe["risk_reasons"].apply(
            lambda values: (
                " / ".join(values)
                if isinstance(values, list)
                else str(values)
            )
        )
    )

    # 대응안 목록을 읽기 쉬운 문자열로 변환
    display_dataframe["recommended_actions_text"] = (
        display_dataframe[
            "recommended_actions"
        ].apply(
            lambda values: (
                " / ".join(values)
                if isinstance(values, list)
                else str(values)
            )
        )
    )

    # 날짜를 YYYY-MM-DD 형식으로 변경
    date_columns = [
        "base_date",
        "depletion_date",
        "next_inbound_date",
        "expected_completion_date",
        "due_date",
    ]

    for column in date_columns:
        display_dataframe[column] = (
            pd.to_datetime(
                display_dataframe[column]
            )
            .dt.strftime("%Y-%m-%d")
        )

    return display_dataframe


def render_dashboard(dataframe):
    """
    공급망 운영 대시보드를 Streamlit 화면에 표시합니다.
    """

    st.subheader("공급망 운영 대시보드")

    st.caption(
        "현재재고, 안전재고, 입고일, 생산완료일과 "
        "납기일을 Python 규칙으로 비교한 결과입니다."
    )

    # -------------------------------------------------
    # 1. 상단 핵심 지표 계산
    # -------------------------------------------------

    total_count = len(dataframe)

    danger_count = int(
        (
            dataframe["risk_grade"] == "위험"
        ).sum()
    )

    caution_count = int(
        (
            dataframe["risk_grade"] == "주의"
        ).sum()
    )

    normal_count = int(
        (
            dataframe["risk_grade"] == "정상"
        ).sum()
    )

    stock_shortage_count = int(
        (
            dataframe["current_stock"]
            < dataframe["safety_stock"]
        ).sum()
    )

    late_count = int(
        (
            dataframe["expected_completion_date"]
            > dataframe["due_date"]
        ).sum()
    )

    # -------------------------------------------------
    # 2. 핵심 지표 표시
    # -------------------------------------------------

    metric_col1, metric_col2, metric_col3 = (
        st.columns(3)
    )

    metric_col1.metric(
        "전체 품목",
        f"{total_count}개",
    )

    metric_col2.metric(
        "위험 품목",
        f"{danger_count}개",
    )

    metric_col3.metric(
        "주의 품목",
        f"{caution_count}개",
    )

    metric_col4, metric_col5, metric_col6 = (
        st.columns(3)
    )

    metric_col4.metric(
        "정상 품목",
        f"{normal_count}개",
    )

    metric_col5.metric(
        "안전재고 부족",
        f"{stock_shortage_count}개",
    )

    metric_col6.metric(
        "납기 지연 예상",
        f"{late_count}개",
    )

    st.divider()

    # -------------------------------------------------
    # 3. 검색·필터 영역
    # -------------------------------------------------

    st.markdown("### 품목 조회 및 필터")

    filter_col1, filter_col2 = st.columns(2)

    supplier_options = sorted(
        dataframe["supplier"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_suppliers = (
        filter_col1.multiselect(
            "협력사 선택",
            options=supplier_options,
            default=supplier_options,
        )
    )

    grade_options = [
        "위험",
        "주의",
        "정상",
    ]

    selected_grades = (
        filter_col2.multiselect(
            "위험등급 선택",
            options=grade_options,
            default=grade_options,
        )
    )

    keyword = st.text_input(
        "품목코드 또는 품목명 검색",
        placeholder="예: WH-202 또는 배터리",
    )

    # -------------------------------------------------
    # 4. 필터 적용
    # -------------------------------------------------

    filtered_dataframe = dataframe[
        dataframe["supplier"].isin(
            selected_suppliers
        )
        & dataframe["risk_grade"].isin(
            selected_grades
        )
    ].copy()

    if keyword:
        normalized_keyword = (
            keyword.strip().lower()
        )

        code_match = (
            filtered_dataframe["item_code"]
            .astype(str)
            .str.lower()
            .str.contains(
                normalized_keyword,
                na=False,
            )
        )

        name_match = (
            filtered_dataframe["item_name"]
            .astype(str)
            .str.lower()
            .str.contains(
                normalized_keyword,
                na=False,
            )
        )

        filtered_dataframe = (
            filtered_dataframe[
                code_match | name_match
            ]
        )

    st.write(
        f"조회 결과: "
        f"**{len(filtered_dataframe)}개 품목**"
    )

    # -------------------------------------------------
    # 5. 품목 표 표시
    # -------------------------------------------------

    display_dataframe = (
        make_display_dataframe(
            filtered_dataframe
        )
    )

    display_columns = [
        "item_code",
        "item_name",
        "supplier",
        "current_stock",
        "safety_stock",
        "completion_rate",
        "expected_completion_date",
        "due_date",
        "risk_grade",
    ]

    column_names = {
        "item_code": "품목코드",
        "item_name": "품목명",
        "supplier": "협력사",
        "current_stock": "현재재고",
        "safety_stock": "안전재고",
        "completion_rate": "생산완료율(%)",
        "expected_completion_date": (
            "예상 생산완료일"
        ),
        "due_date": "고객 납기일",
        "risk_grade": "위험등급",
    }

    table_dataframe = display_dataframe[
        display_columns
    ].rename(
        columns=column_names
    )

    st.dataframe(
        table_dataframe,
        width="stretch",
        hide_index=True,
    )

    # -------------------------------------------------
    # 6. 품목별 상세 정보
    # -------------------------------------------------

    st.markdown("### 품목별 판단 근거")

    if filtered_dataframe.empty:
        st.info(
            "선택한 조건에 해당하는 품목이 없습니다."
        )

    else:
        for _, row in (
            filtered_dataframe.iterrows()
        ):
            expander_title = (
                f"{row['item_code']} | "
                f"{row['item_name']} | "
                f"{row['risk_grade']}"
            )

            with st.expander(
                expander_title
            ):
                detail_col1, detail_col2 = (
                    st.columns(2)
                )

                detail_col1.write(
                    f"**협력사:** "
                    f"{row['supplier']}"
                )

                detail_col1.write(
                    f"**현재재고:** "
                    f"{int(row['current_stock']):,}개"
                )

                detail_col1.write(
                    f"**안전재고:** "
                    f"{int(row['safety_stock']):,}개"
                )

                detail_col2.write(
                    f"**생산완료율:** "
                    f"{row['completion_rate']}%"
                )

                expected_completion_date = pd.Timestamp(
                    row["expected_completion_date"]
                ).strftime("%Y-%m-%d")

                due_date = pd.Timestamp(
                    row["due_date"]
                ).strftime("%Y-%m-%d")

                detail_col2.write(
                     f"**예상 생산완료일:** {expected_completion_date}"
                )

                detail_col2.write(
                     f"**고객 납기일:** {due_date}"
                )

                st.markdown("**판단 근거**")

                reasons = row[
                    "risk_reasons"
                ]

                if reasons:
                    for reason in reasons:
                        st.write(
                            f"- {reason}"
                        )
                else:
                    st.write(
                        "- 위험 조건이 확인되지 않았습니다."
                    )

                st.markdown("**권장 대응안**")

                actions = row[
                    "recommended_actions"
                ]

                for action in actions:
                    st.write(
                        f"- {action}"
                    )

    st.divider()

    # -------------------------------------------------
    # 7. 위험 품목 CSV 다운로드
    # -------------------------------------------------

    st.markdown("### 위험 품목 결과 다운로드")

    danger_dataframe = dataframe[
        dataframe["risk_grade"] == "위험"
    ].copy()

    danger_display_dataframe = (
        make_display_dataframe(
            danger_dataframe
        )
    )

    download_columns = [
        "item_code",
        "item_name",
        "supplier",
        "current_stock",
        "safety_stock",
        "completion_rate",
        "expected_completion_date",
        "due_date",
        "risk_grade",
        "risk_reasons_text",
        "recommended_actions_text",
    ]

    download_dataframe = (
        danger_display_dataframe[
            download_columns
        ].rename(
            columns={
                "item_code": "품목코드",
                "item_name": "품목명",
                "supplier": "협력사",
                "current_stock": "현재재고",
                "safety_stock": "안전재고",
                "completion_rate": (
                    "생산완료율(%)"
                ),
                "expected_completion_date": (
                    "예상 생산완료일"
                ),
                "due_date": "고객 납기일",
                "risk_grade": "위험등급",
                "risk_reasons_text": (
                    "판단 근거"
                ),
                "recommended_actions_text": (
                    "권장 대응안"
                ),
            }
        )
    )

    csv_data = download_dataframe.to_csv(
        index=False,
    ).encode("utf-8-sig")

    st.download_button(
        label="위험 품목 CSV 다운로드",
        data=csv_data,
        file_name="danger_items.csv",
        mime="text/csv",
        width="stretch",
    )