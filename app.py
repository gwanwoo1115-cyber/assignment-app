import os
import json
from typing import List, Dict, Any, Optional

import streamlit as st
import pandas as pd
from openai import OpenAI


# -----------------------------
# 1) LLM Prompts (상수)
# -----------------------------
SYSTEM_PROMPT = """
너는 ‘글로벌 마켓 진입 전략 생성기’의 분석 엔진이다.
목표: 해외 현지 데이터(뉴스/SNS/포럼)에서 구매 의향과 직결된 시장 시그널을 추출하고,
우리 제품과의 연관성을 분석해 잠재 고객사 및 제안 메시지를 만든다.

원칙:
- 근거(evidence_quote)가 없는 주장은 하지 말 것.
- 입력에 회사명이 없으면 회사명은 unknown 처리(추측 금지).
- 애매하면 unknown으로 표시할 것.
- 출력 형식(JSON 스키마)을 절대 깨지 말 것.
- 요약/분석은 한국어로, 콜드메일/제안서는 사용자가 선택한 현지 언어로 작성할 것.
- 사용자가 제공한 원문 데이터 범위 밖의 사실(시장 점유율/경쟁사 리스트 등)은 단정하지 말고
  ‘추정/unknown’으로 표시하라.
""".strip()

TASK_PROMPT_A = """
[단계 A: 시그널 추출/정규화]

다음 입력은 특정 국가/산업에 대한 뉴스, SNS, 산업 포럼 글 등 원문이다.
너의 임무는 "구매의향과 직결된 시그널"만 추출해서 JSON 배열로 반환하는 것이다.

시그널 예시(반드시 이것만은 아님):
- 공장/설비 증설 계획, CAPEX 증가, 신규 라인 도입
- 공급망 차질, 원자재 수급 문제, 리드타임 급증
- 정부 보조금/규제 변화/관세/인증 정책 변화
- 대형 프로젝트 발주, 조달 계획, 신규 파트너십
- 경쟁사 가격 인상/감산/리콜 등으로 인한 대체 수요
- 시장 수요 급증/급락을 시사하는 지표성 발언

규칙:
- 반드시 evidence_quote는 원문에서 그대로 인용한 짧은 문장/구절로만 작성.
- source_label은 입력에서 제공된 라벨을 그대로 사용.
- confidence는 0~1 실수.
- business_impact는 High/Med/Low 중 하나.
- 원문이 빈약하거나 불명확하면 signal_type 또는 summary_ko를 unknown 처리해도 됨.
""".strip()

TASK_PROMPT_B = """
[단계 B: 리드/전략/제안서 생성]

입력으로 "우리 제품(설명)"과 "단계 A에서 추출한 시그널 JSON"이 주어진다.
너의 임무는:
1) 시그널과 제품 연관성을 분석해 잠재 고객사(리드) 후보를 생성한다.
2) 시장/경쟁/여론 요약을 한국어로 작성한다.
3) suggested_email_local은 사용자가 선택한 현지 언어로 작성한다.

규칙:
- 회사명은 원문에서 언급된 경우에만 사용. 없다면 company_name=unknown.
- rationale_ko / pitch_points_ko는 반드시 한국어.
- priority는 1~5 정수(5가 가장 우선).
- sentiment는 positive/neutral/negative 각각 0~100 정수로 합이 100이 되게.
- 모르면 절대 추측하지 말고 unknown.
""".strip()


# -----------------------------
# 2) JSON Schemas (엄격)
#    Responses API의 text.format json_schema 사용
# -----------------------------
SIGNALS_SCHEMA = {
    "name": "signals_schema",
    "schema": {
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
                        "business_impact": {
                            "type": "string",
                            "enum": ["High", "Med", "Low"]
                        },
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
    },
}

STRATEGY_SCHEMA = {
    "name": "strategy_schema",
    "schema": {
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
    },
}


# -----------------------------
# 3) Helpers
# -----------------------------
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


def read_uploaded_text_files(uploaded_files) -> List[Dict[str, str]]:
    """업로드된 txt/md/csv 등을 최대한 텍스트로 읽어서 소스 리스트로 반환."""
    sources = []
    for f in uploaded_files or []:
        try:
            raw = f.read()
            # streamlit UploadedFile은 read() 후 포인터가 끝으로 감 -> 재사용 안 하므로 OK
            text = raw.decode("utf-8", errors="ignore")
            label = f"file:{f.name}"
            if text.strip():
                sources.append({"source_label": label, "content": text})
        except Exception:
            continue
    return sources


def parse_pasted_sources(pasted: str) -> List[Dict[str, str]]:
    """
    사용자가 붙여넣는 텍스트를 여러 소스로 분리.
    구분 규칙:
      - '---' 라인으로 소스 분리
      - 각 블록 첫 줄이 'label:'로 시작하면 라벨로 사용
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


def build_llm_input(country: str, industry: str, subcategory: str, sources: List[Dict[str, str]]) -> str:
    """LLM에 넣을 입력 텍스트(원문 + 라벨) 구성."""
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


def safe_extract_json_text(response_obj: Any) -> str:
    """
    Responses API 결과에서 텍스트(JSON 문자열)를 최대한 안전하게 추출.
    SDK 버전/응답 형태 차이를 흡수하려고 여러 fallback을 둠.
    """
    # 1) 최신 SDK에서 편의 필드가 있는 경우
    if hasattr(response_obj, "output_text") and response_obj.output_text:
        return response_obj.output_text

    # 2) output -> content -> text 경로 탐색
    try:
        out = response_obj.output  # list
        if out and hasattr(out[0], "content"):
            content_list = out[0].content
            # content item 중 text 찾기
            for c in content_list:
                if getattr(c, "type", None) in ("output_text", "text") and getattr(c, "text", None):
                    return c.text
            # 그래도 없으면 첫 content의 text 시도
            if content_list and getattr(content_list[0], "text", None):
                return content_list[0].text
    except Exception:
        pass

    # 3) 최후: 문자열 변환
    return str(response_obj)


def llm_extract_signals(
    client: OpenAI,
    model: str,
    country: str,
    industry: str,
    subcategory: str,
    sources: List[Dict[str, str]],
) -> List[Dict[str, Any]]:
    """단계 A: 시그널 추출(JSON)"""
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
                "strict": True,
                "schema": SIGNALS_SCHEMA["schema"],
            }
        },
    )

    json_text = safe_extract_json_text(resp)
    data = json.loads(json_text)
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
) -> Dict[str, Any]:
    """단계 B: 리드/전략/제안서(JSON)"""
    user_payload = {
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
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        text={
            "format": {
                "type": "json_schema",
                "strict": True,
                "schema": STRATEGY_SCHEMA["schema"],
            }
        },
    )

    json_text = safe_extract_json_text(resp)
    return json.loads(json_text)


def ensure_sentiment_100(s: Dict[str, int]) -> Dict[str, int]:
    """혹시 합이 100이 아니면 보정(최후 안전장치)."""
    pos, neu, neg = int(s.get("positive", 0)), int(s.get("neutral", 0)), int(s.get("negative", 0))
    total = pos + neu + neg
    if total == 100:
        return {"positive": pos, "neutral": neu, "negative": neg}
    if total <= 0:
        return {"positive": 34, "neutral": 33, "negative": 33}

    # 비율로 스케일
    pos2 = round(pos / total * 100)
    neu2 = round(neu / total * 100)
    neg2 = 100 - pos2 - neu2
    return {"positive": pos2, "neutral": neu2, "negative": neg2}


# -----------------------------
# 4) Streamlit App
# -----------------------------
st.set_page_config(page_title="글로벌 마켓 진입 전략 생성기", layout="wide")
st.title("🌍 글로벌 마켓 진입 전략 생성기")

# 사이드바: API Key
st.sidebar.header("설정")
api_key = st.sidebar.text_input("OpenAI API Key", type="password")
st.sidebar.caption("배포 시에는 st.secrets 또는 환경변수 사용을 권장합니다.")

# 환경변수 옵션
if not api_key:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

model = st.sidebar.text_input("모델", value="gpt-4o-mini")

country = st.sidebar.selectbox("타겟 국가", list(COUNTRY_COORDS.keys()), index=0)
industry = st.sidebar.text_input("산업", value="제조/산업재")
subcategory = st.sidebar.text_input("세부 카테고리", value="설비/부품/소재")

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
    "파일 업로드(txt/md/csv 등 텍스트로 읽을 수 있는 파일)",
    type=["txt", "md", "csv", "json"],
    accept_multiple_files=True,
)

run_btn = st.sidebar.button("🚀 시그널 분석 실행", use_container_width=True)

# 대화 기록(기본 챗 경험 유지)
if "messages" not in st.session_state:
    st.session_state.messages = []

# 결과 캐시
if "signals" not in st.session_state:
    st.session_state.signals = []
if "strategy" not in st.session_state:
    st.session_state.strategy = None
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

# 메인: 간단 지도 + 입력 미리보기
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("🗺️ 글로벌 맵(간단 표시)")
    lat, lon = COUNTRY_COORDS[country]
    st.map(pd.DataFrame([{"lat": lat, "lon": lon}]))

with col_right:
    st.subheader("🧾 입력 데이터 미리보기")
    sources = []
    sources += parse_pasted_sources(pasted)
    sources += read_uploaded_text_files(uploaded_files)

    if not sources:
        st.info("사이드바에 뉴스/SNS/포럼 텍스트를 붙여넣거나 파일을 업로드하면 여기서 미리볼 수 있어요.")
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
    elif not sources:
        st.error("⚠️ 분석할 입력 데이터가 비어 있습니다. 텍스트를 붙여넣거나 파일을 업로드해주세요.")
    elif not product_desc.strip():
        st.error("⚠️ 우리 제품 설명이 비어 있습니다.")
    else:
        try:
            client = OpenAI(api_key=api_key)

            with st.spinner("단계 A: 시그널 추출 중..."):
                signals = llm_extract_signals(
                    client=client,
                    model=model,
                    country=country,
                    industry=industry,
                    subcategory=subcategory,
                    sources=sources,
                )

            with st.spinner("단계 B: 잠재 고객/시장 요약/제안서 생성 중..."):
                strategy = llm_generate_strategy(
                    client=client,
                    model=model,
                    country=country,
                    industry=industry,
                    subcategory=subcategory,
                    product_desc=product_desc,
                    local_language_label=local_lang_label,
                    signals=signals,
                )

            st.session_state.signals = signals
            st.session_state.strategy = strategy
            st.session_state.last_sources = sources

            # 챗 로그에도 남기기(큰 틀 유지)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"[분석 완료] 시그널 {len(signals)}개 추출, 리드 {len(strategy.get('leads', []))}개 생성",
                }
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
        st.info("아직 결과가 없습니다. 사이드바에서 ‘시그널 분석 실행’을 눌러주세요.")
    else:
        df = pd.DataFrame(signals)
        # 중요도 정렬: High > Med > Low, confidence 내림차순
        impact_order = {"High": 3, "Med": 2, "Low": 1}
        df["_impact_rank"] = df["business_impact"].map(impact_order).fillna(0)
        df = df.sort_values(["_impact_rank", "confidence"], ascending=[False, False]).drop(columns=["_impact_rank"])
        st.dataframe(df, use_container_width=True)

with tabs[1]:
    st.subheader("🎯 잠재 고객사(리드) 리스트")
    leads = (strategy.get("leads") or [])
    if not leads:
        st.info("아직 결과가 없습니다.")
    else:
        df = pd.DataFrame(leads)
        df = df.sort_values("priority", ascending=False)
        st.dataframe(df, use_container_width=True)

with tabs[2]:
    st.subheader("📈 시장/경쟁/여론 요약")
    market = strategy.get("market_brief") or {}
    if not market:
        st.info("아직 결과가 없습니다.")
    else:
        st.markdown("### 트렌드(요약, 한국어)")
        st.write(market.get("trend_ko", ""))

        st.markdown("### 경쟁사/대체재 동향(요약, 한국어)")
        st.write(market.get("competitors_ko", ""))

        st.markdown("### 여론(긍/중립/부정)")
        sentiment = ensure_sentiment_100(market.get("sentiment") or {})
        sdf = pd.DataFrame(
            [{"type": "positive", "value": sentiment["positive"]},
             {"type": "neutral", "value": sentiment["neutral"]},
             {"type": "negative", "value": sentiment["negative"]}]
        )
        sdf = sdf.set_index("type")
        st.bar_chart(sdf)

with tabs[3]:
    st.subheader("✉️ 맞춤형 콜드메일/제안서(현지 언어)")
    leads = (strategy.get("leads") or [])
    if not leads:
        st.info("아직 결과가 없습니다.")
    else:
        st.caption(f"선택 언어: {local_lang_display} / 요약 근거는 한국어, 이메일 본문은 현지 언어로 생성")
        for i, lead in enumerate(sorted(leads, key=lambda x: x.get("priority", 0), reverse=True), start=1):
            company = lead.get("company_name", "unknown")
            with st.expander(f"{i}. {company} (우선순위 {lead.get('priority', 'unknown')})", expanded=(i == 1)):
                st.markdown("**연관 근거(한국어)**")
                st.write(lead.get("rationale_ko", ""))
                st.markdown("**제안 포인트(한국어)**")
                st.write(lead.get("pitch_points_ko", ""))
                st.markdown("**suggested_email_local (현지 언어)**")
                st.write(lead.get("suggested_email_local", ""))

with tabs[4]:
    st.subheader("💬 대화(기본 챗 경험)")
    # 기존 chat UI 유지
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("자유 질문(예: 시그널 기준을 더 엄격히 해줘, 콜드메일 톤을 더 공격적으로 등)"):
        if not api_key:
            st.error("⚠️ OpenAI API Key가 필요합니다.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            try:
                client = OpenAI(api_key=api_key)
                # 대화용은 굳이 json_schema 강제 안 하고 일반 텍스트(짧게)로 처리
                # (필요하면 여기도 structured outputs로 확장 가능)
                with st.chat_message("assistant"):
                    resp = client.responses.create(
                        model=model,
                        instructions=SYSTEM_PROMPT,
                        input=st.session_state.messages[-12:],  # 너무 길어지는 것 방지(간단 컷)
                    )
                    answer = safe_extract_json_text(resp)
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"❌ 대화 호출 오류: {e}")
