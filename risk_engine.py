import pandas as pd


def calculate_risk(row):
    """
    한 품목의 재고·입고·생산·납기 정보를 이용해
    위험등급, 판단 근거와 대응안을 계산합니다.
    """

    danger_reasons = []
    caution_reasons = []
    actions = []

    current_stock = int(row["current_stock"])
    safety_stock = int(row["safety_stock"])

    depletion_date = pd.Timestamp(
        row["depletion_date"]
    )
    inbound_date = pd.Timestamp(
        row["next_inbound_date"]
    )
    completion_date = pd.Timestamp(
        row["expected_completion_date"]
    )
    due_date = pd.Timestamp(
        row["due_date"]
    )

    # 1. 현재재고와 안전재고 비교
    if current_stock < safety_stock:
        shortage = safety_stock - current_stock

        danger_reasons.append(
            f"현재재고가 안전재고보다 "
            f"{shortage:,}개 부족합니다."
        )

        actions.append(
            "긴급 추가 입고 또는 "
            "대체재고 확보를 검토합니다."
        )

    elif current_stock == safety_stock:
        caution_reasons.append(
            "현재재고가 안전재고와 같아 "
            "재고 여유가 없습니다."
        )

        actions.append(
            "재고 사용량을 매일 확인합니다."
        )

    # 2. 재고소진일과 다음 입고일 비교
    if depletion_date < inbound_date:
        gap_days = (
            inbound_date - depletion_date
        ).days

        danger_reasons.append(
            f"다음 입고 전에 {gap_days}일의 "
            "재고 공백이 예상됩니다."
        )

        actions.append(
            "입고일 조정 또는 대체재고 확보 "
            "가능 여부를 확인합니다."
        )

    elif depletion_date == inbound_date:
        caution_reasons.append(
            "재고소진일과 다음 입고일이 같아 "
            "일정 여유가 없습니다."
        )

        actions.append(
            "입고 시간과 재고소진 예상 시간을 "
            "확인합니다."
        )

    # 3. 생산완료일과 납기일 비교
    if completion_date > due_date:
        delay_days = (
            completion_date - due_date
        ).days

        danger_reasons.append(
            f"예상 생산완료일이 고객 납기일보다 "
            f"{delay_days}일 늦습니다."
        )

        actions.append(
            "생산 우선순위 조정, 잔업 또는 "
            "부분 선출하를 검토합니다."
        )

    elif completion_date == due_date:
        caution_reasons.append(
            "예상 생산완료일과 고객 납기일이 같아 "
            "일정 여유가 없습니다."
        )

        actions.append(
            "공정 진행률과 출하 준비 상태를 "
            "매일 확인합니다."
        )

    # 4. 최종 위험등급 결정
    if len(danger_reasons) >= 2:
        risk_grade = "위험"

    elif danger_reasons or caution_reasons:
        risk_grade = "주의"

    else:
        risk_grade = "정상"

        actions.append(
            "현행 생산·입고 계획을 유지하고 "
            "정기적으로 모니터링합니다."
        )

    # 중복된 대응안 제거
    unique_actions = list(
        dict.fromkeys(actions)
    )

    planned_quantity = int(
        row["planned_quantity"]
    )
    completed_quantity = int(
        row["completed_quantity"]
    )

    completion_rate = round(
        completed_quantity
        / planned_quantity
        * 100,
        1,
    )

    return {
        "risk_grade": risk_grade,
        "danger_count": len(danger_reasons),
        "risk_reasons": (
            danger_reasons
            + caution_reasons
        ),
        "recommended_actions": unique_actions,
        "completion_rate": completion_rate,
    }


def evaluate_dataframe(dataframe):
    """
    CSV의 전체 품목에 위험 계산을 적용합니다.
    """

    evaluated = dataframe.copy()

    results = evaluated.apply(
        calculate_risk,
        axis=1,
    )

    evaluated["risk_grade"] = results.apply(
        lambda result: result["risk_grade"]
    )

    evaluated["danger_count"] = results.apply(
        lambda result: result["danger_count"]
    )

    evaluated["risk_reasons"] = results.apply(
        lambda result: result["risk_reasons"]
    )

    evaluated["recommended_actions"] = results.apply(
        lambda result: result[
            "recommended_actions"
        ]
    )

    evaluated["completion_rate"] = results.apply(
        lambda result: result[
            "completion_rate"
        ]
    )

    return evaluated