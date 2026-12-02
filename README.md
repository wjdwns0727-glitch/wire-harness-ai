# 와이어 하네스 공급망 운영지원 AI

CSV 기반 Python 위험 계산과 PDF 기반 RAG 검색을 결합한 **와이어 하네스 공급망 운영지원 AI 프로토타입**입니다. Streamlit UI에서 샘플 또는 사용자 CSV를 분석하고, 품목별 재고·생산·납기 위험을 규칙 기반으로 계산하며, 일반 문서 질문은 PDF RAG로 처리합니다.

> 본 프로젝트의 업체명, 품목코드, 재고량, 생산 및 납기 데이터는 과제 수행을 위한 가상 데이터입니다.

## 0. 빠르게 따라 하기

발표("부품이 부족하거나 늦어질 위험을 알려주는 AI")를 보고 직접 해 보려는 분을 위한 요약입니다. 자세한 설명은 아래 1절부터 있습니다.

### 준비물

- Python 3.10 이상 (python.org)
- Gemini API 키 (Google AI Studio에서 무료로 발급)

### 실행 순서 (Windows PowerShell 기준)

```powershell
# 1. 이 저장소를 내려받은 폴더에서 가상환경 만들기
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. 필요한 도구 한 번에 설치 (requirements.txt = 이 코드가 쓰는 도구 목록)
pip install -r requirements.txt

# 3. .env.example 파일을 복사해 이름을 .env로 바꾸고, 안에 본인 API 키를 적기
copy .env.example .env

# 4. 앱 실행 (브라우저가 자동으로 열림)
python -m streamlit run app.py
```

> `.env`에는 개인 API 키가 들어가므로 GitHub에 올리지 않습니다. `.gitignore`에 이미 제외되어 있습니다.

### 재현 성공 확인

왼쪽 사이드바에서 **샘플 데이터 사용**을 선택하고, `data/wire_harness_rag_data.pdf`를 PDF 업로드 칸에 올린 뒤 **AI 운영지원** 탭에서 질문합니다.

| 질문 | 기대 결과 | 확인하는 것 |
|---|---|---|
| 위험등급이 위험인 품목과 대응안을 모두 알려줘. | WH-102, WH-202와 각 대응안 | Python 규칙으로 계산한 등급 |
| WH-999의 현재재고와 납기일을 알려줘. | WH-999 품목을 확인할 수 없다는 안내 | 없는 품목은 AI 호출 전에 차단 |
| 오늘 서울의 날씨를 알려줘. | 문서에서 확인할 수 없다는 안내 | 관련도 0.50 미만 질문 차단 (날씨 질문 0.4446) |

### 판정까지 AI에게 맡기면? (코드 없이 5분)

`ai_only_prompt.txt`의 내용을 Gemini 앱에 그대로 붙여넣고, **새 채팅에서 5번** 물어본 뒤 정답과 비교합니다.

- 정답 (Python 규칙, `risk_engine.py`): WH-101 정상, WH-102 위험, WH-103 주의, WH-201 주의, WH-202 위험, WH-203 정상, WH-301 주의, WH-302 주의
- 2026-12-02 결과 (Gemini 앱, 4 Hydrogen, 사고 수준 낮음): 40칸 중 38칸 정답. 5번 중 2번은 WH-203을 '주의'로 판정
- 같은 데이터인데 회차마다 등급이 달라질 수 있고, 어느 답이 틀렸는지는 직접 계산해야 알 수 있어 이 프로젝트는 등급을 Python 규칙으로 계산합니다.
- 품목 8개, 5회 반복으로 확인한 작은 규모의 결과입니다.

### 내 자료로 바꿔 쓰기

| 단계 | 이번 프로젝트의 값 | 내 자료로 할 때 | 고칠 곳 |
|---|---|---|---|
| 자료 준비 | 품목 하나 = PDF 한 쪽 | 내 PDF로 교체 | 앱에서 업로드 |
| 자르기 | 400자, 100자 겹침 | 같은 질문으로 다시 비교 | `rag_module.py`의 `chunk_size` |
| 찾기 | Gemini Embedding + FAISS, 8개 | 그대로 | - |
| 거르기 | 관련도 0.50 미만 차단 | 같은 질문으로 다시 비교 | `rag_module.py`의 `MIN_RELEVANCE_SCORE`, `relevance_threshold_test.py` |
| 계산 | 위험 조건 2개 이상이면 위험 | 내 규칙으로 교체 | `risk_engine.py` |
| 설명 | Gemini, 역할 문장 | 역할 문장 한 줄 수정 | `rag_module.py`의 프롬프트 첫 줄 |

예) 기계공학과: 장비 매뉴얼 PDF + 점검 주기 규칙 / 화학생명공학과: MSDS + 유효기간 규칙 / 전자공학과: 데이터시트 + 허용 전압 규칙

## 1. 최종 구현 범위

- **CSV 운영데이터 분석**: 필수 컬럼·숫자·날짜·중복·수량 관계를 Python에서 검증
- **규칙 기반 위험 판정**: 현재재고/안전재고, 재고소진일/입고일, 생산완료일/납기일 비교
- **정확 조회 가드레일**: 품목코드는 exact match로 조회하고 미존재 품목은 LLM 호출 전에 차단
- **PDF RAG**: PyMuPDF → Chunking → Gemini Embedding → FAISS → Gemini 답변
- **질문 라우팅**: CSV 운영질문과 PDF 문서질문을 분리
- **운영 대시보드**: KPI, 협력사·위험등급 필터, 품목 상세 조회 및 CSV 다운로드
- **구조화 로그**: 사용자 질문 원문과 API Key를 남기지 않고 JSON 로그 생성
- **컨테이너/클라우드 배포**: Docker → Artifact Registry → Google Cloud Run
- **비밀정보 관리**: 로컬 `.env`, Cloud Run에서는 Secret Manager 사용

## 2. 시스템 흐름

```text
사용자
  ↓
Streamlit Web UI
  ├─ CSV 운영데이터
  │    ↓
  │  입력 검증 → Python 위험엔진 → 정확 조회/필터 → Gemini 설명
  │
  └─ PDF 운영자료
       ↓
     PyMuPDF → Chunking → Gemini Embedding → FAISS
       ↓
     품목코드/위험등급 정확 검색 또는 일반 유사도 검색
       ↓
     Gemini 답변

공통 운영 계층
Docker → Artifact Registry → Cloud Run
Secret Manager → GOOGLE_API_KEY
Cloud Logging ← 구조화 JSON 로그
```

## 3. 사용 기술

| 영역 | 기술 |
|---|---|
| UI | Streamlit |
| 정형 데이터 | pandas |
| 위험 판정 | Python rule engine |
| PDF 로딩 | PyMuPDF / `PyMuPDFLoader` |
| RAG | LangChain, FAISS |
| Embedding | `gemini-embedding-001` |
| 생성형 모델 | `gemini-3.6-flash` |
| 설정 | python-dotenv |
| 컨테이너 | Docker |
| 클라우드 | Google Cloud Run, Artifact Registry |
| 보안 | Secret Manager, 전용 Service Account |
| 관측성 | Cloud Logging / JSON structured logging |

2026-08-13 기준 `gemini-3.6-flash`와 `gemini-embedding-001` 모델 ID는 Google AI for Developers 공식 문서에서 유효성을 재확인했습니다.

## 4. 프로젝트 구조

```text
wire-harness-ai/
├─ app.py
├─ agent_service.py
├─ config.py
├─ dashboard.py
├─ data_service.py
├─ logging_service.py
├─ query_utils.py
├─ rag_module.py
├─ risk_engine.py
├─ requirements.txt
├─ Dockerfile
├─ .dockerignore
├─ .gitignore
├─ .env.example            (복사해서 .env로 이름을 바꾸고 API 키 입력)
│
├─ data/
│  ├─ sample_supply_chain.csv
│  ├─ sample_supply_chain_test.csv
│  └─ wire_harness_rag_data.pdf   (문서 질문용 PDF)
│
├─ relevance_threshold_test.py
├─ relevance_threshold_question_results.csv
└─ relevance_threshold_summary.csv
```

### 주요 파일 역할

| 파일 | 역할 |
|---|---|
| `app.py` | Streamlit UI, CSV/PDF 업로드, 질문·근거 표시 |
| `agent_service.py` | 질문 라우팅, 구조화 데이터 조회, Gemini 응답 생성/정리 |
| `risk_engine.py` | 재고·입고·생산·납기 비교와 위험등급 계산 |
| `data_service.py` | CSV 형식/값 검증, SHA-256 해시 생성 |
| `rag_module.py` | PDF 로딩, Chunking, FAISS, RAG 검색 및 PDF 가드레일 |
| `query_utils.py` | 품목코드·위험등급 질문 추출 공통 유틸리티 |
| `logging_service.py` | 구조화 JSON 로그 및 민감정보 마스킹 |
| `config.py` | 환경변수·모델·버전 등 공통 설정 |
| `dashboard.py` | KPI, 필터, 테이블, 상세 조회 |

## 5. 위험 판정 규칙

위험등급은 Gemini가 새로 추론하지 않고 Python 규칙으로 계산합니다.

| 비교 | 조건 | 처리 |
|---|---|---|
| 재고 | 현재재고 < 안전재고 | 위험 조건 |
| 재고 | 현재재고 = 안전재고 | 주의 조건 |
| 입고 | 재고소진일 < 다음 입고일 | 위험 조건 |
| 입고 | 재고소진일 = 다음 입고일 | 주의 조건 |
| 납기 | 예상 생산완료일 > 고객 납기일 | 위험 조건 |
| 납기 | 예상 생산완료일 = 고객 납기일 | 주의 조건 |
| 최종 등급 | 위험 조건 2개 이상 | 위험 |
| 최종 등급 | 위험/주의 조건 1개 이상 | 주의 |
| 최종 등급 | 해당 조건 없음 | 정상 |

기본 샘플 데이터 8개 품목의 결과는 **위험 2개 / 주의 4개 / 정상 2개**입니다.

## 6. PDF RAG 설정

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=100,
    length_function=len,
    separators=["\n\n", "\n", " ", ""],
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

llm = ChatGoogleGenerativeAI(
    model=SETTINGS.gemini_model,
    max_retries=2,
)
```

일반 유사도 검색은 최대 `k=8`개 문서 조각을 사용하며, 품목코드와 위험등급 질문은 별도 exact-search 경로를 우선 사용합니다.

## 7. `MIN_RELEVANCE_SCORE = 0.50` 선정 근거

일반 PDF 질문의 유사도 검색 결과를 무조건 Gemini에 전달하지 않기 위해 최소 관련도 기준을 사용합니다.

```python
MIN_RELEVANCE_SCORE = 0.50
```

관련 질문 6개와 무관 질문 6개를 대상으로 `0.30~0.70`을 비교했습니다.

| 임계값 | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 6 | 0 | 6 | 0 | 0.500 | 0.500 | 1.000 | 0.667 |
| 0.40 | 6 | 4 | 2 | 0 | 0.833 | 0.750 | 1.000 | 0.857 |
| **0.50** | **6** | **6** | **0** | **0** | **1.000** | **1.000** | **1.000** | **1.000** |
| 0.60 | 3 | 6 | 0 | 3 | 0.750 | 1.000 | 0.500 | 0.667 |
| 0.70 | 0 | 6 | 0 | 6 | 0.500 | 0.000 | 0.000 | 0.000 |

- 관련 질문 최소 점수: `0.5821`
- 무관 질문 최대 점수: `0.4446`
- 분리 가능 구간: `0.4446 < threshold <= 0.5821`
- `0.50`에서 FP=0, FN=0으로 가장 균형적인 결과를 확인

따라서 **현재 PDF, chunk_size=400, chunk_overlap=100, gemini-embedding-001 조건에서** `0.50`을 최종 기준으로 유지했습니다. 이 값은 일반적인 RAG의 보편적 최적값이 아니라 본 프로토타입의 현재 데이터와 검색 조건에 대한 실험 결과입니다.

## 8. 멘토 피드백 반영 사항

### 8.1 디버그 `print()` 제거

`rag_module.py`의 질문 원문·문서 미리보기 출력 대신 `logging_service.log_event()`를 사용합니다. Cloud Logging에는 검색 방식, 질문 유형, 문서 수, 최고 관련도 등 운영 메타데이터만 기록합니다.

### 8.2 API Key 검증 시점 개선

API Key를 모듈 import 시점에 검사하지 않고 Gemini/Embedding이 실제 필요한 시점에 `ensure_google_api_key()`로 검증합니다. 로컬 `.env`와 Cloud Run Secret Manager를 같은 설정 구조로 사용합니다.

### 8.3 질문 파싱 공통화

`agent_service.py`와 `rag_module.py`에 중복되어 있던 품목코드·위험등급 추출 로직을 `query_utils.py`로 통합했습니다.

### 8.4 관련도 임계값 실험

기존 임의값이었던 `0.50`을 관련/무관 질문 12개와 5개 threshold로 비교해 근거를 확보했습니다.

## 9. 로컬 실행

### 9.1 가상환경

```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 9.2 패키지 설치

```powershell
pip install -r requirements.txt
```

### 9.3 `.env` 설정

프로젝트 루트에 `.env` 파일을 만들고 API Key를 설정합니다.

```text
GOOGLE_API_KEY=본인의_Gemini_API_Key
APP_ENV=local
GEMINI_MODEL=gemini-3.6-flash
LOG_LEVEL=INFO
```

> `.env`는 제출 ZIP, Docker 이미지, Git 저장소에 포함하지 않습니다.

### 9.4 실행

```powershell
python -m streamlit run app.py
```

## 10. 테스트 질문

### CSV 정확 조회

```text
WH-202의 위험등급, 판단 근거와 대응안을 알려줘.
```

### 미존재 품목 가드레일

```text
WH-999의 현재재고와 납기일을 알려줘.
```

`WH-999`는 CSV에 존재하지 않으므로 `row_count=0`, `llm_used=False`로 차단됩니다.

### PDF 일반 질문

PDF 업로드 후:

```text
이 공급망 운영자료에는 어떤 정보가 기록되어 있는지 알려줘.
```

Cloud Run 최종 검증에서 `pdf_similarity / general / highest_score=0.6036 / minimum_relevance_score=0.5` 구조화 로그를 확인했습니다.

## 11. Docker

```powershell
docker build -t wire-harness-ai:feedback-v7 .

docker run -d --rm `
  --name wire-harness-ai-feedback-v7 `
  -p 8080:8080 `
  --env-file .env `
  -e PORT=8080 `
  wire-harness-ai:feedback-v7
```

Dockerfile은 `COPY . .`을 사용하지 않고 실행에 필요한 파일만 명시적으로 복사합니다. `.dockerignore`는 `.env`, 가상환경, 캐시, 백업 파일 등을 제외합니다.

## 12. Google Cloud 배포 결과

- 프로젝트: `wire-harness-ai`
- 리전: `asia-northeast3` (Seoul)
- Cloud Run 서비스: `wire-harness-ai`
- 최종 컨테이너 이미지 태그: `v10`
- 최종 revision: `wire-harness-ai-00004-jvt`
- 최종 배포 시 트래픽: 100%
- 서비스 URL: 비용과 API 사용량 보호를 위해 공개 저장소에는 적지 않음

Cloud Run에서는 `GOOGLE_API_KEY`를 Secret Manager에서 주입하며, 구조화 애플리케이션 로그는 Cloud Logging의 `jsonPayload`에서 조회합니다.

## 13. 보안 및 로그 원칙

- API Key를 코드·README·제출 ZIP에 직접 작성하지 않음
- 노출 가능성이 있었던 기존 API Key는 회전 후 폐기
- Secret Manager v3 사용, 이전 Secret version 비활성화
- `logging_service.py`에서 `api_key`, `authorization`, `password`, `secret`, `user_question`, `prompt` 필드를 마스킹
- 질문 원문 대신 `question_length`, `query_type`, `search_method` 등 최소 메타데이터 기록

## 14. 최종 검증 상태

- Python `py_compile` 통과
- Streamlit 로컬 실행 확인
- Docker 빌드/컨테이너 실행 확인
- Artifact Registry `v10` push 완료
- Cloud Run `wire-harness-ai-00004-jvt` 배포 및 100% 트래픽 전환
- `WH-202` 정상 품목 질문 성공
- `WH-999` 미존재 품목 차단 성공
- PDF 일반 RAG 질문 성공
- Cloud Logging `rag_search` 구조화 로그 확인

## 15. 향후 개선

- ERP/MES 또는 실제 DB 연동
- 위험 규칙의 현업 기준화 및 설정화
- 사용자 인증·권한 분리
- 테스트 케이스 자동화 및 회귀 테스트
- 장기 로그 기반 품질/비용 모니터링
- `langchain-community` deprecation에 대비한 standalone integration 패키지 전환 검토

## 16. 참고 공식 문서

- Google AI for Developers - Gemini 3.6 Flash: https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash
- Google AI for Developers - Gemini Embedding model: https://ai.google.dev/gemini-api/docs/models/gemini-embedding-001
- Google AI for Developers - Models: https://ai.google.dev/gemini-api/docs/models

---

**검증 기준일: 2026-08-13**
