"""Bilingual (EN/FA) Streamlit Clinical Triage & Explainable AI (Grad-CAM) App."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BASELINE_RESULTS_CSV,
    LABEL_CODES,
    LABEL_TO_IDX,
    SPLITS_CSV,
)
from src.explainability import (  # noqa: E402
    DL_RESULTS_CSV,
    HIGH_RISK_CODES,
    load_inference_artifacts,
    predict_and_explain,
)
from src.i18n import (  # noqa: E402
    get_class_name,
    get_localization_name,
    get_sex_name,
    get_text,
)

DEMO_SAMPLES_CSV = PROJECT_ROOT / "assets" / "demo_samples" / "samples_metadata.csv"

LOCALIZATION_OPTIONS = [
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "unknown",
    "upper extremity",
]
SEX_OPTIONS = ["male", "female", "unknown"]

st.set_page_config(
    page_title="Multimodal Skin Lesion Triage & XAI",
    page_icon=":material/medical_services:",
    layout="wide",
)

# Initialize language and persistent widget defaults cleanly in one place
st.session_state.setdefault("lang", "en")
st.session_state.setdefault("input_source", "samples")
st.session_state.setdefault("explain_target", "auto")
st.session_state.setdefault("patient_age", 50)
st.session_state.setdefault("patient_sex", "male")
st.session_state.setdefault("patient_site", "back")
st.session_state.setdefault("selected_sample_idx", 0)
st.session_state.setdefault("samples_synced_once", False)


@st.cache_resource(show_spinner="Loading multimodal EfficientNet-B0 checkpoint...")
def get_model_artifacts() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Cache trained PyTorch model and tabular preprocessor across reruns."""
    return load_inference_artifacts()


@st.cache_data
def load_available_samples(max_per_class: int = 2) -> tuple[pd.DataFrame, str]:
    """Load local held-out test lesions if data/ exists, else bundled cloud samples."""
    if SPLITS_CSV.is_file():
        df = pd.read_csv(SPLITS_CSV)
        test_df = df[df["split"] == "test"].copy()
        selected_rows = []
        for code in LABEL_CODES:
            subset = test_df[test_df["dx"] == code]
            existing = [
                row
                for _, row in subset.iterrows()
                if (PROJECT_ROOT / str(row["image_path"])).is_file()
            ][:max_per_class]
            selected_rows.extend(existing)
        if selected_rows:
            return pd.DataFrame(selected_rows).reset_index(drop=True), "local"

    if DEMO_SAMPLES_CSV.is_file():
        demo_df = pd.read_csv(DEMO_SAMPLES_CSV)
        valid_rows = [
            row
            for _, row in demo_df.iterrows()
            if (PROJECT_ROOT / str(row["image_path"])).is_file()
        ]
        if valid_rows:
            return pd.DataFrame(valid_rows).reset_index(drop=True), "cloud"

    return pd.DataFrame(), "none"


def toggle_language() -> None:
    """Switch active UI language between English ('en') and Persian ('fa')."""
    st.session_state["lang"] = "fa" if st.session_state.get("lang", "en") == "en" else "en"


def sync_metadata_from_sample(samples_table: pd.DataFrame) -> None:
    """Copy patient metadata of the selected held-out test lesion into widget state."""
    idx = int(st.session_state.get("selected_sample_idx", 0))
    if samples_table.empty or not (0 <= idx < len(samples_table)):
        return
    chosen = samples_table.iloc[idx]
    age_raw = 50 if pd.isna(chosen["age"]) else int(round(float(chosen["age"])))
    sex_raw = "unknown" if pd.isna(chosen["sex"]) else str(chosen["sex"])
    loc_raw = (
        "unknown" if pd.isna(chosen["localization"]) else str(chosen["localization"])
    )
    st.session_state["patient_age"] = max(5, min(95, age_raw))
    st.session_state["patient_sex"] = sex_raw if sex_raw in SEX_OPTIONS else "unknown"
    st.session_state["patient_site"] = (
        loc_raw if loc_raw in LOCALIZATION_OPTIONS else "unknown"
    )


def build_probability_chart_option(
    probabilities: dict[str, float], lang: str, t: dict[str, str]
) -> tuple[dict[str, Any], str, float]:
    """Build Apache ECharts horizontal bar spec backed by a dataframe dataset."""
    rows = []
    for code, prob in probabilities.items():
        risk_tag = t["tag_high_risk"] if code in HIGH_RISK_CODES else t["tag_benign"]
        color = "#e76f51" if code in HIGH_RISK_CODES else "#2a9d8f"
        rows.append(
            {
                "label": f"{get_class_name(code, lang)} ({code}) · [{risk_tag}]",
                "short_name": get_class_name(code, lang),
                "probability_pct": round(prob * 100.0, 2),
                "bar_color": color,
                "risk": risk_tag,
            }
        )

    rows.sort(key=lambda r: float(r["probability_pct"]))
    chart_df = pd.DataFrame(rows)
    top_row = chart_df.iloc[-1]

    # Build two separate series (high risk vs benign) or colored dataset bars via visual mapping
    # Here we encode category labels explicitly and color bars per risk tier without JS formatters.
    chart_df["high_risk_pct"] = [
        r["probability_pct"] if r["risk"] == t["tag_high_risk"] else None for r in rows
    ]
    chart_df["benign_pct"] = [
        r["probability_pct"] if r["risk"] == t["tag_benign"] else None for r in rows
    ]

    option: dict[str, Any] = {
        "legend": {
            "top": 0,
            "data": [t["tag_high_risk"], t["tag_benign"]],
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "valueFormatter": "%.1f%%",
        },
        "grid": {"left": 12, "right": 42, "top": 36, "bottom": 34, "containLabel": True},
        "dataset": {"source": chart_df[["label", "high_risk_pct", "benign_pct"]]},
        "xAxis": {
            "type": "value",
            "name": t["chart_x_label"],
            "nameLocation": "middle",
            "nameGap": 22,
            "min": 0,
            "max": 100,
        },
        "yAxis": {
            "type": "category",
            "axisLabel": {"width": 270, "overflow": "truncate"},
        },
        "series": [
            {
                "type": "bar",
                "name": t["tag_high_risk"],
                "stack": "prob",
                "encode": {"x": "high_risk_pct", "y": "label"},
                "itemStyle": {"color": "#e76f51"},
                "label": {"show": True, "position": "right", "formatter": "{@high_risk_pct}%"},
            },
            {
                "type": "bar",
                "name": t["tag_benign"],
                "stack": "prob",
                "encode": {"x": "benign_pct", "y": "label"},
                "itemStyle": {"color": "#2a9d8f"},
                "label": {"show": True, "position": "right", "formatter": "{@benign_pct}%"},
            },
        ],
    }
    return option, str(top_row["short_name"]), float(top_row["probability_pct"])


lang: str = str(st.session_state["lang"])
t = get_text(lang)

# Apply lightweight RTL flow only when Persian is active (preserve ECharts LTR canvas & focus rings)
if lang == "fa":
    st.html(
        """
        <style>
          .stMainBlockContainer, [data-testid="stSidebarContent"] {
            direction: rtl;
            text-align: right;
            font-family: "Vazirmatn", "Tahoma", "Segoe UI", sans-serif;
          }
          [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
            text-align: right;
          }
          .stEchartsChart, .echarts-for-react, canvas {
            direction: ltr;
          }
        </style>
        """
    )

# Top header row with 1-click language switcher icon button
hdr_col, lang_col = st.columns([6.3, 1.2], vertical_alignment="center")
with hdr_col:
    st.title(t["title"])
    st.caption(t["subtitle"])
with lang_col:
    st.button(
        t["lang_btn"],
        icon=":material/translate:",
        key="lang_toggle_btn",
        on_click=toggle_language,
        width="stretch",
        help=t["lang_help"],
    )

st.warning(t["disclaimer_body"], title=t["disclaimer_title"])

try:
    model, preprocessor, device, meta = get_model_artifacts()
except FileNotFoundError as exc:
    st.error(t["load_error_body"].format(error=exc), title=t["load_error_title"])
    st.stop()

samples_df, samples_mode = load_available_samples(max_per_class=2)
has_samples = not samples_df.empty
if not has_samples and st.session_state["input_source"] == "samples":
    st.session_state["input_source"] = "upload"

if has_samples and not st.session_state["samples_synced_once"]:
    sync_metadata_from_sample(samples_df)
    st.session_state["samples_synced_once"] = True

with st.sidebar:
    st.header(t["sidebar_case"])
    source_options = ["samples", "upload"] if has_samples else ["upload"]
    if st.session_state["input_source"] not in source_options:
        st.session_state["input_source"] = source_options[0]

    input_source = st.segmented_control(
        t["input_source_label"],
        options=source_options,
        key="input_source",
        format_func=lambda opt: t["source_samples"] if opt == "samples" else t["source_upload"],
        selection_mode="single",
        width="stretch",
    )
    if input_source is None:
        input_source = source_options[0]

    active_image: Image.Image | None = None
    ground_truth_code: str | None = None
    case_caption = ""

    if input_source == "samples" and has_samples:
        if int(st.session_state["selected_sample_idx"]) >= len(samples_df):
            st.session_state["selected_sample_idx"] = 0

        selected_idx = st.selectbox(
            t["select_sample_label"],
            options=list(range(len(samples_df))),
            key="selected_sample_idx",
            on_change=sync_metadata_from_sample,
            args=(samples_df,),
            format_func=lambda i: (
                f"{samples_df.iloc[i]['image_id']} | "
                f"{str(samples_df.iloc[i]['dx']).upper()} — "
                f"{get_class_name(str(samples_df.iloc[i]['dx']), lang)}"
            ),
        )
        chosen = samples_df.iloc[int(selected_idx)]
        img_path = PROJECT_ROOT / str(chosen["image_path"])
        with Image.open(img_path) as raw_img:
            active_image = raw_img.convert("RGB").copy()

        ground_truth_code = str(chosen["dx"])
        case_caption = t["active_case_test"].format(
            image_id=chosen["image_id"], lesion_id=chosen["lesion_id"]
        )
        st.caption(
            t["local_source_note"] if samples_mode == "local" else t["samples_source_note"]
        )
    else:
        uploaded = st.file_uploader(
            t["upload_label"],
            type=["jpg", "jpeg", "png"],
            key="uploaded_lesion_file",
        )
        if uploaded is not None:
            with Image.open(uploaded) as raw_img:
                active_image = raw_img.convert("RGB").copy()
            case_caption = t["active_case_upload"].format(filename=uploaded.name)

    st.header(t["sidebar_meta"])
    age = st.slider(
        t["age_label"],
        min_value=5,
        max_value=95,
        key="patient_age",
    )
    sex = st.selectbox(
        t["sex_label"],
        options=SEX_OPTIONS,
        key="patient_sex",
        format_func=lambda s: get_sex_name(s, lang),
    )
    localization = st.selectbox(
        t["site_label"],
        options=LOCALIZATION_OPTIONS,
        key="patient_site",
        format_func=lambda s: get_localization_name(s, lang),
    )

    st.header(t["sidebar_xai"])
    explain_options = ["auto"] + LABEL_CODES
    explain_choice = st.selectbox(
        t["gradcam_target_label"],
        options=explain_options,
        key="explain_target",
        format_func=lambda code: (
            t["gradcam_auto"]
            if code == "auto"
            else f"{get_class_name(code, lang)} ({code})"
        ),
    )
    explain_class_idx = None if explain_choice == "auto" else LABEL_TO_IDX[explain_choice]

    st.divider()
    st.caption(
        t["backbone_caption"].format(
            backbone=meta["backbone_name"], epoch=meta["epoch"], device=device
        )
    )

if active_image is None:
    st.info(t["upload_prompt"])
    st.stop()

with st.spinner(t["spinner_infer"]):
    result = predict_and_explain(
        image=active_image,
        age=float(age),
        sex=str(sex),
        localization=str(localization),
        model=model,
        preprocessor=preprocessor,
        device=device,
        explain_class_idx=explain_class_idx,
    )

if case_caption:
    st.markdown(case_caption)
if ground_truth_code is not None:
    gt_label = f"{get_class_name(ground_truth_code, lang)} ({ground_truth_code})"
    status = t["match"] if result["pred_code"] == ground_truth_code else t["mismatch"]
    st.markdown(t["ground_truth_line"].format(label=gt_label, status=status))

pred_display_name = get_class_name(result["pred_code"], lang)
explain_display_name = get_class_name(result["explain_code"], lang)
risk_short = t["risk_high"] if result["pred_code"] in HIGH_RISK_CODES else t["risk_low"]

m1, m2, m3, m4 = st.columns(4)
m1.metric(t["metric_pred"], pred_display_name, border=True)
m2.metric(t["metric_conf"], f"{result['confidence'] * 100:.1f}%", border=True)
m3.metric(t["metric_risk"], risk_short, border=True)
m4.metric(t["metric_mel"], f"{result['melanoma_probability'] * 100:.1f}%", border=True)

if result["melanoma_alert"]:
    st.error(
        t["mel_alert_body"].format(prob=result["melanoma_probability"] * 100.0),
        title=t["mel_alert_title"],
    )

st.subheader(
    t["xai_header"].format(name=explain_display_name, code=result["explain_code"])
)
c1, c2, c3 = st.columns(3)
c1.image(
    result["original_rgb"],
    caption=t["cap_orig"],
    alt=t["alt_orig"],
    width="stretch",
)
c2.image(
    result["heatmap_grayscale"],
    caption=t["cap_heat"],
    alt=t["alt_heat"].format(code=result["explain_code"]),
    clamp=True,
    width="stretch",
)
c3.image(
    result["cam_overlay_rgb"],
    caption=t["cap_over"].format(code=result["explain_code"].upper()),
    alt=t["alt_over"].format(name=explain_display_name),
    width="stretch",
)

st.subheader(t["chart_header"])
st.caption(t["chart_subtitle"])
chart_option, top_name, top_prob = build_probability_chart_option(
    result["probabilities"], lang, t
)
st.echarts_chart(
    chart_option,
    height=60 + 36 * len(LABEL_CODES),
    alt=t["chart_alt"].format(top_name=top_name, top_prob=top_prob),
)

exp = st.expander(t["methodology_title"], on_change="rerun")
if exp.open:
    st.markdown(t["methodology_md"])
    if DL_RESULTS_CSV.is_file() and BASELINE_RESULTS_CSV.is_file():
        bench_df = pd.concat(
            [pd.read_csv(BASELINE_RESULTS_CSV), pd.read_csv(DL_RESULTS_CSV)],
            ignore_index=True,
        )
        st.dataframe(
            bench_df.style.format(
                {
                    "balanced_accuracy": "{:.4f}",
                    "macro_f1": "{:.4f}",
                    "macro_roc_auc": "{:.4f}",
                    "melanoma_recall": "{:.4f}",
                    "accuracy": "{:.4f}",
                }
            ),
            alt=t["bench_alt"],
            width="stretch",
        )

st.divider()
st.caption(t["footer_copyright"])
