import os
import json
from typing import List, Dict, Any

import streamlit as st
import pandas as pd
from openai import OpenAI


# =========================================================
# 1) 프롬프트(상수)
# =========================================================
SYSTEM_PROMPT = """
너는 ‘글로벌 마켓 진입 전략 생성기’의 분석 엔진이다.
목표: 해외 현지 데이터(뉴스/SNS/포럼)에서 구매 의향과 직결된 시장 시그널을 추출하고,
우리 제품과의 연관성을 분석해 잠재 고객사 및 제안 메시지를 만든다.

원칙:
- 근거(evidence_quote)가 없는 주장은 하지 말 것.
- 입력에 회사명이 없으면 company_name은 unknown 처리(추측 금지).
- 애매하면 unknown으로 표시할 것.
- 출력 형식(JSON 스키마)을 절대 깨지 말 것.
- 요약/분석은 한국어로, 콜드메일/제안서는 사용자가 선택한 현지 언어로 작성할 것.
- 사용자가 제공한 원문 데이터 범위 밖의 사실(시장 점유율/경쟁사 리스트 등)은 단정하지 말고 unknown/추정으로 표시하라.
""".strip()

TASK_PROMPT_A = """
[단계 A: 시그널 추출/정규화]

다음 입력은 특정 국가/산업에 대한 뉴스, SNS, 산업 포럼 글 등 원문이다.
너의 임무는 "구매의향과 직결된 시그널"만 추출해서 JSON 배열로 반환하는 것이다.

시그널 예시:
- 공장/설비 증설, CAPEX 증가, 신규 라인 도입
- 공급망 차질, 원자재 수급 문제, 리드타임 급증
- 정부 보조금/규제 변화/관세/인증 정책 변화
- 대형 프로젝트 발주/조달 계획/파트너십
- 경쟁사 가격 인상/감산/리콜 → 대체 수요
- 수요 급증/급락을 시사하는 지표성 발언

규칙:
- evidence_quote는 원문에서 그대로 인용한 짧은 문장/구절만.
- source_label은 입력에서 제공된 라벨을 그대로 사용.
- confidence는 0~1 실수.
- business_impact는 High/Med/Low 중 하나.
- 불명확하면 unknown 허용(추측 금지).
""".strip()

TASK_PROMPT_B = """
[단계 B: 리드/전략/제안서 생성]

입력으로 "우리 제품(설명)"과 "단계 A 시그널 JSON"이 주어진다.
너의 임무는:
1) 시그널과 제품 연관성을 분석해 잠재 고객사(리드) 후보를 생성
2) 시장/경쟁/여론 요약을 한국어로 작성
3) suggested_email_local은 사용자가 선택한 현지 언어로 작성

규칙:
- 회사명은 원문에 등장한 경우에만 사용. 없으면 company_name=unknown.
- rationale_ko / pitch_points_ko는 반드시 한국어.
- priority는 1~5 정수(5가 가장 우선).
- sentiment는 positive/neutral/negative 각각 0~100 정수로 합이 100.
- 모르면 unknown, 절대 추측하지 말 것.
""".strip()


# =========================================================
# 2) 엄격 JSON 스키마(Structured Outputs)
#   ✅ 중요: text.format.name 필수 (에러 해결 포인트)
# =========================================================
SIGNALS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "signals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "signal_type": {"type": "string"},
                    "summary_ko": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "source_label": {"type": "string"},
                    "confidence": {"type": "number"},
                    "business_impact": {"type": "string", "enum": ["High", "Med", "Low"]},
                },
                "required": [
                    "signal_type",
                    "summary_ko",
                    "evidence_quote",
                    "source_label",
                    "confidence",
                    "business_impact",
                ],
            },
        }
    },
    "required": ["signals"],
}

STRATEGY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "leads": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "company_name": {"type": "string"},
                    "rationale_ko": {"type": "string"},
                    "pitch_points_ko": {"type": "string"},
                    "priority": {"type": "integer"},
                    "suggested_email_local": {"type": "string"},
                },
                "required": [
                    "company_name",
                    "rationale_ko",
                    "pitch_points_ko",
                    "priority",
                    "suggested_email_local",
                ],
            },
        },
        "market_brief": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "trend_ko": {"type": "string"},
                "competitors_ko": {"type": "string"},
                "sentiment": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "positive": {"type": "integer"},
                        "neutral": {"type": "integer"},
                        "negative": {"type": "integer"},
                    },
                    "required": ["positive", "neutral", "negative"],
                },
            },
            "required": ["trend_ko", "competitors_ko", "sentiment"],
        },
    },
    "required": ["leads", "market_brief"],
}


# =========================================================
# 3) 선택지(산업/세부카테고리) 확장
# =========================================================
INDUSTRY_CATALOG: Dict[str, List[str]] = {
    "제조/산업재": [
        "산업용 설비", "공장 자동화", "로보틱스", "산업용 부품/베어링", "펌프/밸브",
        "공압/유압", "산업용 센서/계측", "예지보전/CMMS", "품질검사/비전", "안전/방폭",
        "물류/창고 자동화", "포장/패키징 설비",
    ],
    "반도체/디스플레이": [
        "전공정 장비", "후공정 장비", "검사/측정", "클린룸/유틸리티", "케미컬/가스",
        "웨이퍼/소재", "패키징/기판", "디스플레이 소재/장비",
    ],
    "배터리/에너지저장": [
        "양극재/음극재", "전해질/분리막", "셀/모듈/팩", "제조장비", "BMS", "리사이클링",
        "ESS", "충전 인프라",
    ],
    "자동차/모빌리티": [
        "전장/ECU", "ADAS/자율주행", "EV 파워트레인", "차체/샤시", "경량화 소재",
        "타이어", "애프터마켓/정비", "플릿/커넥티드",
    ],
    "의료/헬스케어": [
        "의료기기", "체외진단(IVD)", "디지털 헬스", "병원 IT/EMR", "원격의료",
        "제약 생산/CMO", "바이오 소부장",
    ],
    "IT/소프트웨어(B2B)": [
        "SaaS", "데이터/BI", "보안", "클라우드/DevOps", "CRM/마케팅 자동화",
        "ERP/SCM", "AI/ML 플랫폼", "고객지원/컨택센터",
    ],
    "소비재/리테일": [
        "뷰티/화장품", "식품/음료", "패션", "리테일 테크", "D2C/이커머스", "프랜차이즈",
    ],
    "농식품/Agri": [
        "스마트팜", "농자재", "식품 가공", "콜드체인", "축산 테크",
    ],
    "건설/인프라": [
        "스마트시티", "건설장비", "BIM/스마트건설", "수처리/환경", "철도/항만",
    ],
}

LOCAL_LANG_OPTIONS = [
    ("영어 (en)", "English"),
    ("일본어 (ja)", "Japanese"),
    ("중국어 (zh)", "Chinese"),
    ("스페인어 (es)", "Spanish"),
    ("베트남어 (vi)", "Vietnamese"),
    ("태국어 (th)", "Thai"),
    ("독일어 (de)", "German"),
    ("프랑스어 (fr)", "French"),
]

COUNTRY_COORDS = {
    "대한민국": (37.5665, 126.9780),
    "일본": (35.6762, 139.6503),
    "미국": (38.9072, -77.0369),
    "독일": (52.5200, 13.4050),
    "프랑스": (48.8566, 2.3522),
    "베트남": (21.0278, 105.8342),
    "인도": (28.6139, 77.2090),
    "브라질": (-15.7939, -47.8828),
    "멕시코": (19.4326, -99.1332),
}


# =========================================================
# 4) 유틸
# =========================================================
def parse_pasted_sources(pasted: str) -> List[Dict[str, str]]:
    """
    붙여넣기 입력을 여러 소스로 분리
    - "\n---\n" 기준 분리
    - 각 블록 첫 줄이 "label:"이면 라벨로 사용
    """
    pasted = (pasted or "").strip()
    if not pasted:
        return []
    blocks = [b.strip() for b in pasted.split("\n---\n") if b.strip()]
    sources = []
    for i, b in enumerate(blocks, start=1):
        lines = b.splitlines()
        label = f"paste:{i}"
        content = b
        if lines and lines[0].lower().startswith("label:"):
            label = lines[0].split(":", 1)[1].strip() or label
            content = "\n".join(lines[1:]).strip()
        if content.strip():
            sources.append({"source_label": label, "content": content})
    return sources


def read_uploaded_text_files(uploaded_files) -> List[Dict[str, str]]:
    sources = []
    for f in uploaded_files or []:
        try:
            raw = f.read()
            text = raw.decode("utf-8", errors="ignore")
            if text.strip():
                sources.append({"source_label": f"file:{f.name}", "content": text})
        except Exception:
            continue
    return sources


def build_llm_input(country: str, industry: str, subcategory: str, sources: List[Dict[str, str]]) -> str:
    header = f"""[메타 정보]
- 타겟 국가: {country}
- 산업: {industry}
- 세부 카테고리: {subcategory}

[원문 데이터]
"""
    body_parts = []
    for s in sources:
        body_parts.append(f"## SOURCE_LABEL: {s['source_label']}\n{s['content']}")
    return header + "\n\n".join(body_parts)


def safe_extract_text(resp: Any) -> str:
    # 최신 SDK: output_text
    if hasattr(resp, "output_text") and resp.output_text:
        return resp.output_text
    # fallback: 구조 탐색
    try:
        out = resp.output
        if out and hasattr(out[0], "content"):
            for c in out[0].content:
                if getattr(c, "type", None) in ("output_text", "text") and getattr(c, "text", None):
                    return c.text
            if out[0].content and getattr(out[0].content[0], "text", None):
                return out[0].content[0].text
    except Exception:
        pass
    return str(resp)


def ensure_sentiment_100(s: Dict[str, int]) -> Dict[str, int]:
    pos = int(s.get("positive", 0))
    neu = int(s.get("neutral", 0))
    neg = int(s.get("negative", 0))
    total = pos + neu + neg
    if total == 100:
        return {"positive": pos, "neutral": neu, "negative": neg}
    if total <= 0:
        return {"positive": 34, "neutral": 33, "negative": 33}
    pos2 = round(pos / total * 100)
    neu2 = round(neu / total * 100)
    neg2 = 100 - pos2 - neu2
    return {"positive": pos2, "neutral": neu2, "negative": neg2}


# =========================================================
# 5) LLM 호출(2단계)
#   ✅ text.format.name 추가로 오류 해결
# =========================================================
def llm_extract_signals(client: OpenAI, model: str, country: str, industry: str, subcategory: str, sources: List[Dict[str, str]]):
    input_text = build_llm_input(country, industry, subcategory, sources)

    resp = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=[
            {"role": "developer", "content": TASK_PROMPT_A},
            {"role": "user", "content": input_text},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "signals_schema",       # ✅ 필수
                "strict": True,
                "schema": SIGNALS_SCHEMA,
            }
        },
    )

    data = json.loads(safe_extract_text(resp))
    return data["signals"]


def llm_generate_strategy(
    client: OpenAI,
    model: str,
    country: str,
    industry: str,
    subcategory: str,
    product_desc: str,
    local_language_label: str,
    signals: List[Dict[str, Any]],
):
    payload = {
        "country": country,
        "industry": industry,
        "subcategory": subcategory,
        "product_description": product_desc,
        "local_language": local_language_label,
        "signals": signals,
    }

    resp = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=[
            {"role": "developer", "content": TASK_PROMPT_B},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "strategy_schema",      # ✅ 필수
                "strict": True,
                "schema": STRATEGY_SCHEMA,
            }
        },
    )

    return json.loads(safe_extract_text(resp))


# =========================================================
# 6) Streamlit UI
# =========================================================
st.set_page_config(page_title="글로벌 마켓 진입 전략 생성기", layout="wide")
st.title("🌍 글로벌 마켓 진입 전략 생성기")

st.sidebar.header("설정")
api_key = st.sidebar.text_input("OpenAI API Key", type="password")
if not api_key:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

model = st.sidebar.text_input("모델", value="gpt-4o-mini")

country = st.sidebar.selectbox("타겟 국가", list(COUNTRY_COORDS.keys()), index=0)

# ✅ 산업/세부 카테고리: 선택지 + 직접 입력
industry_options = ["직접 입력"] + list(INDUSTRY_CATALOG.keys())
industry_choice = st.sidebar.selectbox("산업", industry_options, index=1)

if industry_choice == "직접 입력":
    industry = st.sidebar.text_input("산업(직접 입력)", value="제조/산업재")
    subcategory = st.sidebar.text_input("세부 카테고리(직접 입력)", value="산업용 센서/계측")
else:
    industry = industry_choice
    sub_options = ["직접 입력"] + INDUSTRY_CATALOG.get(industry, [])
    sub_choice = st.sidebar.selectbox("세부 카테고리", sub_options, index=1 if len(sub_options) > 1 else 0)
    if sub_choice == "직접 입력":
        subcategory = st.sidebar.text_input("세부 카테고리(직접 입력)", value="")
    else:
        subcategory = sub_choice

product_desc = st.sidebar.text_area(
    "우리 제품(1~3문장 설명)",
    value="예) 산업용 센서 기반 예지보전 솔루션. 공장 설비의 이상 징후를 조기에 탐지해 다운타임과 유지보수 비용을 절감.",
    height=120,
)

local_lang_display = st.sidebar.selectbox("콜드메일/제안서 언어", [x[0] for x in LOCAL_LANG_OPTIONS], index=0)
local_lang_label = dict(LOCAL_LANG_OPTIONS)[local_lang_display]

st.sidebar.markdown("---")
st.sidebar.subheader("입력 데이터")
pasted = st.sidebar.text_area(
    "뉴스/SNS/포럼 텍스트 붙여넣기 (여러 개는 --- 로 구분)",
    placeholder="label: source1\n(본문...)\n\n---\n\nlabel: source2\n(본문...)",
    height=220,
)
uploaded_files = st.sidebar.file_uploader(
    "파일 업로드(txt/md/csv/json 등 텍스트로 읽을 수 있는 파일)",
    type=["txt", "md", "csv", "json"],
    accept_multiple_files=True,
)

run_btn = st.sidebar.button("🚀 시그널 분석 실행", use_container_width=True)

# 대화 기록(큰 틀 유지)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "signals" not in st.session_state:
    st.session_state.signals = []
if "strategy" not in st.session_state:
    st.session_state.strategy = None

# 메인 상단: 지도 + 미리보기
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("🗺️ 글로벌 맵(간단 표시)")
    lat, lon = COUNTRY_COORDS[country]
    st.map(pd.DataFrame([{"lat": lat, "lon": lon}]))

with col_right:
    st.subheader("🧾 입력 데이터 미리보기")
    sources: List[Dict[str, str]] = []
    sources += parse_pasted_sources(pasted)
    sources += read_uploaded_text_files(uploaded_files)

    if not sources:
        st.info("사이드바에 텍스트를 붙여넣거나 파일을 업로드하면 미리볼 수 있어요.")
    else:
        preview_rows = [{"source_label": s["source_label"], "chars": len(s["content"])} for s in sources]
        st.dataframe(pd.DataFrame(preview_rows), use_container_width=True)
        with st.expander("원문 일부 보기"):
            for s in sources[:5]:
                st.markdown(f"**{s['source_label']}**")
                st.code(s["content"][:800] + ("..." if len(s["content"]) > 800 else ""))

st.markdown("---")

# 분석 실행
if run_btn:
    if not api_key:
        st.error("⚠️ OpenAI API Key를 입력하거나 환경변수 OPENAI_API_KEY를 설정해주세요.")
        st.stop()
    if not sources:
        st.error("⚠️ 분석할 입력 데이터가 비어 있습니다.")
        st.stop()
    if not product_desc.strip():
        st.error("⚠️ 우리 제품 설명이 비어 있습니다.")
        st.stop()
    if not (industry or "").strip() or not (subcategory or "").strip():
        st.error("⚠️ 산업/세부 카테고리를 입력해주세요.")
        st.stop()

    try:
        client = OpenAI(api_key=api_key)

        with st.spinner("단계 A: 시그널 추출 중..."):
            signals = llm_extract_signals(client, model, country, industry, subcategory, sources)

        with st.spinner("단계 B: 잠재 고객/시장 요약/제안서 생성 중..."):
            strategy = llm_generate_strategy(
                client, model, country, industry, subcategory, product_desc, local_lang_label, signals
            )

        st.session_state.signals = signals
        st.session_state.strategy = strategy

        st.session_state.messages.append(
            {"role": "assistant", "content": f"[분석 완료] 시그널 {len(signals)}개, 리드 {len(strategy.get('leads', []))}개 생성"}
        )
        st.success("✅ 분석 완료! 아래 탭에서 결과를 확인하세요.")

    except Exception as e:
        st.error(f"❌ 모델 호출/파싱 중 오류가 발생했습니다: {e}")

# 결과 탭
tabs = st.tabs(["(탭1) 시그널", "(탭2) 잠재 고객사", "(탭3) 시장/여론", "(탭4) 콜드메일/제안서", "💬 대화"])

signals = st.session_state.signals or []
strategy = st.session_state.strategy or {}

with tabs[0]:
    st.subheader("📌 시그널 리스트")
    if not signals:
        st.info("아직 결과가 없습니다. ‘시그널 분석 실행’을 눌러주세요.")
    else:
        df = pd.DataFrame(signals)
        impact_order = {"High": 3, "Med": 2, "Low": 1}
        df["_impact_rank"] = df["business_impact"].map(impact_order).fillna(0)
        df = df.sort_values(["_impact_rank", "confidence"], ascending=[False, False]).drop(columns=["_impact_rank"])
        st.dataframe(df, use_container_width=True)

with tabs[1]:
    st.subheader("🎯 잠재 고객사(리드) 리스트")
    leads = strategy.get("leads") or []
    if not leads:
        st.info("아직 결과가 없습니다.")
    else:
        df = pd.DataFrame(leads).sort_values("priority", ascending=False)
        st.dataframe(df, use_container_width=True)

with tabs[2]:
    st.subheader("📈 시장/경쟁/여론 요약")
    market = strategy.get("market_brief") or {}
    if not market:
        st.info("아직 결과가 없습니다.")
    else:
        st.markdown("### 트렌드(한국어)")
        st.write(market.get("trend_ko", ""))

        st.markdown("### 경쟁/대체재 동향(한국어)")
        st.write(market.get("competitors_ko", ""))

        st.markdown("### 여론(긍/중립/부정)")
        sentiment = ensure_sentiment_100(market.get("sentiment") or {})
        sdf = pd.DataFrame(
            [{"type": "positive", "value": sentiment["positive"]},
             {"type": "neutral", "value": sentiment["neutral"]},
             {"type": "negative", "value": sentiment["negative"]}]
        ).set_index("type")
        st.bar_chart(sdf)

with tabs[3]:
    st.subheader("✉️ 맞춤형 콜드메일/제안서(현지 언어)")
    leads = strategy.get("leads") or []
    if not leads:
        st.info("아직 결과가 없습니다.")
    else:
        st.caption(f"선택 언어: {local_lang_display}")
        for i, lead in enumerate(sorted(leads, key=lambda x: x.get("priority", 0), reverse=True), start=1):
            company = lead.get("company_name", "unknown")
            with st.expander(f"{i}. {company} (우선순위 {lead.get('priority', 'unknown')})", expanded=(i == 1)):
                st.markdown("**연관 근거(한국어)**")
                st.write(lead.get("rationale_ko", ""))
                st.markdown("**제안 포인트(한국어)**")
                st.write(lead.get("pitch_points_ko", ""))
                st.markdown("**이메일/제안서(현지 언어)**")
                st.write(lead.get("suggested_email_local", ""))

with tabs[4]:
    st.subheader("💬 대화(기본 챗 경험 유지)")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("자유 질문(예: 시그널 기준 더 엄격히 / 콜드메일 톤 변경 등)"):
        if not api_key:
            st.error("⚠️ OpenAI API Key가 필요합니다.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            try:
                client = OpenAI(api_key=api_key)
                with st.chat_message("assistant"):
                    resp = client.responses.create(
                        model=model,
                        instructions=SYSTEM_PROMPT,
                        input=st.session_state.messages[-12:],  # 길이 제한
                    )
                    answer = safe_extract_text(resp)
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"❌ 대화 호출 오류: {e}")
