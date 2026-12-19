"""
EduPredict AI - Student Success & Early Alert Portal
====================================================
A university-style management information system for identifying students
at risk of dropping out, built for Pakistani universities:

  * 4.0 GPA scale, letter grades, CGPA / probation rules, 75 % attendance rule
  * Pakistani programmes, universities, scholarships and fee processes
  * Case management register, batch scoring, cohort analytics, model insights

Run from the project root:   streamlit run app/app.py
"""

import json
import random
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pakistan_grading import (  # noqa: E402
    ATTENDANCE_MIN, DEGREE_LEVELS, GRADE_TABLE, MIN_CGPA, DEANS_LIST_GPA,
    gpa_to_letter, percentage_to_grade,
)
from src.predict import (  # noqa: E402
    FORM_COLUMNS, REQUIRED_FORM, load_stage, predict_batch, predict_student,
)
from src.recommendations import EDU_LEVELS, generate_recommendations  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DB_PATH = PROCESSED / "edupredict_records.db"
PROCESSED.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="EduPredict AI | Student Success Portal",
                   page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

# ===========================================================================
# CONSTANTS (Pakistani university context)
# ===========================================================================
NAVY, GREEN, GOLD = "#0B2545", "#0B6E4F", "#C9A227"
RISK_COLORS = {"Low": "#15803D", "Moderate": "#D97706", "High": "#B91C1C"}
CASE_STATUSES = ["New alert", "Advisor contacted", "Intervention in progress",
                 "Monitoring", "Resolved"]

PROGRAMMES = {
    "BS Computer Science": "Computer Science",
    "BS Software Engineering": "Computer Science",
    "BS Information Technology": "Computer Science",
    "BS Artificial Intelligence": "Computer Science",
    "BS Data Science": "Computer Science",
    "BE Electrical Engineering": "Engineering",
    "BE Mechanical Engineering": "Engineering",
    "BE Civil Engineering": "Engineering",
    "BE Chemical Engineering": "Engineering",
    "BBA (Business Administration)": "Business Administration",
    "BS Accounting & Finance": "Business Administration",
    "BS Marketing": "Business Administration",
    "MBBS": "Medicine", "BDS": "Medicine", "Pharm-D": "Medicine", "BS Nursing": "Medicine",
    "LLB (5-year)": "Law",
    "BS Economics": "Economics",
    "BS Education / B.Ed": "Education",
    "BS Psychology": "Social Sciences", "BS Sociology": "Social Sciences",
    "BS International Relations": "Social Sciences", "BS Mass Communication": "Social Sciences",
    "BS Physics": "Natural Sciences", "BS Chemistry": "Natural Sciences",
    "BS Mathematics": "Natural Sciences", "BS Biotechnology": "Natural Sciences",
    "BA / BS English": "Arts", "BS Urdu": "Arts", "BS Fine Arts & Design": "Arts",
}
GROUP_REPRESENTATIVE = {
    "Computer Science": "BS Computer Science", "Engineering": "BE Electrical Engineering",
    "Business Administration": "BBA (Business Administration)", "Medicine": "MBBS",
    "Law": "LLB (5-year)", "Economics": "BS Economics", "Education": "BS Education / B.Ed",
    "Social Sciences": "BS Psychology", "Natural Sciences": "BS Physics", "Arts": "BA / BS English",
}
UNIVERSITIES = [
    "University of the Punjab", "Quaid-i-Azam University",
    "National University of Sciences and Technology (NUST)",
    "COMSATS University Islamabad", "Karachi University", "University of Sindh",
    "University of Peshawar", "University of Balochistan",
    "Bahauddin Zakariya University", "Lahore University of Management Sciences (LUMS)",
    "Other HEC-recognised university",
]
SCHOLARSHIPS = [
    "None", "University merit scholarship", "HEC Need-Based Scholarship",
    "Ehsaas Undergraduate Scholarship", "PEEF (Punjab Educational Endowment Fund)",
    "Other provincial / government scholarship", "Endowment / Zakat fund",
]
FEE_STATUS = ["Fees cleared / up to date", "Dues pending (current semester)",
              "Defaulter (previous semester dues)"]
EDU_OPTIONS = ["Not recorded"] + [EDU_LEVELS[k] for k in sorted(EDU_LEVELS)]
EDU_TO_CODE = {v: k for k, v in EDU_LEVELS.items()}
STAGE_OPTIONS = {"After Semester 1 (Early Warning)": 1,
                 "After Semester 2 (Progress Review)": 2}

FIRST = ["Ali", "Ahmed", "Hassan", "Usman", "Bilal", "Hamza", "Zain", "Omar", "Fatima",
         "Ayesha", "Maryam", "Zara", "Amina", "Hira", "Sana", "Noor", "Areeba", "Saad"]
LAST = ["Khan", "Malik", "Chaudhry", "Butt", "Qureshi", "Siddiqui", "Ansari", "Shah",
        "Rana", "Sheikh", "Baloch", "Rizvi", "Abbasi", "Raza", "Mirza", "Hussain"]

# ===========================================================================
# STYLE
# ===========================================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1400px; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, #0F3560 100%); }}
[data-testid="stSidebar"] * {{ color: #E8EEF6; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.15); }}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] * {{ color: #0B2545 !important; }}
.brand {{ padding: 6px 0 14px 0; }}
.brand .t {{ font-size: 21px; font-weight: 800; letter-spacing: .2px; }}
.brand .s {{ font-size: 11px; letter-spacing: 1.3px; color: #9DB4CE; text-transform: uppercase; }}

.topbar {{
    background: linear-gradient(115deg, #102A43 0%, #0F766E 100%);
    color: white;
    border-radius: 16px;
    padding: 30px 35px;
    margin-bottom: 25px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.12);
}}

.topbar .eyebrow {{
    color: #9FE8DC !important;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}}

.topbar h1 {{
    margin: 0;
    font-size: 32px;
    font-weight: 800;
    color: #FFFFFF !important;
    line-height: 1.3;
}}

.topbar p {{
    margin: 10px 0 0 0;
    font-size: 15px;
    color: #E6FFFA !important;
    line-height: 1.6;
}}

.card {{ background: white; border: 1px solid #E3E8EF; border-radius: 14px; padding: 18px 20px;
  box-shadow: 0 1px 3px rgba(11,37,69,.06); height: 100%; }}
.card .l {{ font-size: 11.5px; font-weight: 700; letter-spacing: .9px; text-transform: uppercase; color: #64748B; }}
.card .v {{ font-size: 30px; font-weight: 800; color: {NAVY}; margin-top: 4px; line-height: 1.1; }}
.card .n {{ font-size: 12.5px; color: #64748B; margin-top: 4px; }}
.pill {{ display:inline-block; padding: 4px 12px; border-radius: 999px; color: white; font-weight: 700; font-size: 12.5px; }}
.section {{ font-size: 17px; font-weight: 700; color: {NAVY}; margin: 22px 0 8px 0;
  padding-left: 10px; border-left: 4px solid {GOLD}; }}
.action {{ background: #fff; border: 1px solid #E3E8EF; border-left: 5px solid #94A3B8; border-radius: 10px;
  padding: 12px 16px; margin-bottom: 10px; }}
.action.Critical {{ border-left-color: #B91C1C; background: #FEF6F6; }}
.action.High {{ border-left-color: #EA580C; }}
.action.Medium {{ border-left-color: #CA8A04; }}
.action.Low {{ border-left-color: #15803D; }}
.action .h {{ font-weight: 700; color: {NAVY}; font-size: 14.5px; }}
.action .b {{ font-size: 13.5px; color: #334155; margin: 4px 0 6px 0; }}
.action .m {{ font-size: 12px; color: #64748B; }}
.note {{ background: #F1F5F9; border-radius: 10px; padding: 12px 16px; font-size: 13px; color: #334155; }}
.warn {{ background: #FFF7ED; border: 1px solid #FED7AA; border-radius: 10px; padding: 12px 16px; font-size: 13px; color: #7C2D12; }}
div[data-testid="stForm"] {{ border: 1px solid #E3E8EF; border-radius: 14px; padding: 18px; background: #FBFCFE; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)



# ===========================================================================
# EDU PREDICT AI - VISUAL IMPROVEMENTS
# ===========================================================================
st.markdown("""
<style>

/* ===== MAIN PAGE ===== */
.stApp {
    background-color: #F4F7FB;
    color: #253247;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
}

/* ===== ALL FORM LABELS ===== */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stMarkdown p {
    color: #253247;
}

[data-testid="stWidgetLabel"] p {
    font-size: 15px !important;
    font-weight: 650 !important;
}

/* ===== INPUT BOXES ===== */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
    min-height: 44px;
}

/* Input focus */
.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border: 1px solid #0B6E4F !important;
    box-shadow: 0 0 0 2px rgba(11,110,79,0.12) !important;
}

/* ===== DROPDOWN ===== */
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] * {
    color: #172B4D !important;
}

/* Dropdown menu */
div[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="menu"] * {
    color: #172B4D !important;
}

/* ===== RADIO AND CHECKBOX ===== */
.stRadio label,
.stCheckbox label {
    color: #253247 !important;
    font-weight: 500 !important;
}

.stRadio p,
.stCheckbox p {
    color: #253247 !important;
}

/* ===== TABS / PROGRESS NAVIGATION ===== */
.stTabs [data-baseweb="tab"] {
    color: #475569 !important;
    font-weight: 650 !important;
    font-size: 14px !important;
}

.stTabs [aria-selected="true"] {
    color: #B8324A !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #C83F55 !important;
}

/* ===== BUTTONS ===== */
.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    background-color: #C83F55 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
    padding: 9px 19px !important;
    transition: 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover,
.stDownloadButton button:hover {
    background-color: #A92F45 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* ===== FORM CONTAINER ===== */
div[data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE4ED !important;
    border-radius: 14px !important;
    padding: 22px !important;
    box-shadow: 0 3px 12px rgba(11,37,69,0.05);
}

/* ===== METRIC CARDS ===== */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E1E8F0;
    border-radius: 12px;
    padding: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #526078 !important;
}

div[data-testid="stMetricValue"] {
    color: #0B2545 !important;
    font-weight: 800 !important;
}

/* ===== DATA TABLES ===== */
div[data-testid="stDataFrame"] {
    border: 1px solid #DCE4ED;
    border-radius: 10px;
    overflow: hidden;
}

/* ===== CAPTIONS ===== */
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #526078 !important;
}

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B2545, #123D60) !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown {
    color: #E8EEF6 !important;
}

[data-testid="stSidebar"] input {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #172B4D !important;
}

/* ===== ALERTS ===== */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* ===== DIVIDERS ===== */
hr {
    border-color: #DCE4ED !important;
}

/* ===== FOOTER ===== */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



def topbar(title, subtitle):
    st.markdown(f"""
    <div class="topbar">
        <div class="eyebrow">STUDENT ANALYTICS</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="section">{text}</div>', unsafe_allow_html=True)


def card(label, value, note=""):
    st.markdown(f'<div class="card"><div class="l">{label}</div><div class="v">{value}</div>'
                f'<div class="n">{note}</div></div>', unsafe_allow_html=True)


def pill(text, color):
    return f'<span class="pill" style="background:{color}">{text}</span>'


# ===========================================================================
# DATABASE (case register)
# ===========================================================================
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            assessed_at TEXT, student_id TEXT, name TEXT, university TEXT,
            programme TEXT, program_group TEXT, degree_level TEXT, term TEXT,
            stage TEXT, cgpa REAL, dropout_probability REAL, risk_level TEXT,
            standing TEXT, case_status TEXT, advisor_notes TEXT,
            is_demo INTEGER, form_json TEXT)
    """)
    return conn


def save_record(form, result, term, is_demo=False):
    conn = db()
    conn.execute(
        "INSERT INTO records (assessed_at, student_id, name, university, programme, program_group,"
        " degree_level, term, stage, cgpa, dropout_probability, risk_level, standing, case_status,"
        " advisor_notes, is_demo, form_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), form.get("student_id"), form.get("name"),
         form.get("university"), form.get("programme"), form.get("program_group"),
         form.get("degree_level"), term, result["stage"], float(result["cgpa"]),
         float(result["dropout_probability"]), result["risk_level"],
         result["standing"]["label"],
         "New alert" if result["risk_level"] != "Low" else "Monitoring", "",
         int(is_demo), json.dumps(form, default=str)))
    conn.commit()
    conn.close()


def load_records():
    conn = db()
    df = pd.read_sql_query("SELECT * FROM records ORDER BY id DESC", conn)
    conn.close()
    return df


def update_case(record_id, status, notes):
    conn = db()
    conn.execute("UPDATE records SET case_status=?, advisor_notes=? WHERE id=?",
                 (status, notes, int(record_id)))
    conn.commit()
    conn.close()


def delete_records(where, params=()):
    conn = db()
    conn.execute(f"DELETE FROM records WHERE {where}", params)
    conn.commit()
    conn.close()


# ===========================================================================
# DATA HELPERS
# ===========================================================================
@st.cache_data(show_spinner=False)
def read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def reference_cohort():
    path = RAW / "pakistan_candidate.xlsx"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_excel(path)
    df["Level"] = df["Level"].astype(str).str.replace(r"\[\]", "", regex=True)
    return df.drop_duplicates(subset=[c for c in df.columns if c != "StudentID"])


@st.cache_data(show_spinner=False)
def model_metadata():
    out = {}
    for stage in ("early_warning", "later_stage"):
        try:
            out[stage] = load_stage(stage)[1]
        except FileNotFoundError:
            out[stage] = None
    return out


def models_ready():
    return all(model_metadata().values())


def edu_code(label):
    return EDU_TO_CODE.get(label)


def make_demo_cohort(n=80, seed=7):
    """Sample realistic students from the unified training data (demo only)."""
    train = read_csv(PROCESSED / "unified_train.csv")
    pt = train[train["source"] == "Portugal"].sample(n, random_state=seed)
    rng = random.Random(seed)
    rows = []
    for i, (_, r) in enumerate(pt.iterrows(), start=1):
        later = rng.random() < 0.6 and r["sem2_courses_registered"] > 0

        def gpa_form(n_):
            reg, passed = r[f"sem{n_}_courses_registered"], r[f"sem{n_}_courses_passed"]
            return round(float(r[f"sem{n_}_semester_gpa"] * passed / reg), 2) if reg > 0 else 0.0

        group = r["program_group"]
        rows.append({
            "student_id": f"2026-{group[:2].upper()}-{i:03d}",
            "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "university": rng.choice(UNIVERSITIES[:10]),
            "programme": GROUP_REPRESENTATIVE.get(group, "BBA (Business Administration)"),
            "program_group": group, "degree_level": "Undergraduate",
            "current_semester": 2 if later else 1, "age": int(r["age"]),
            "gender": rng.choice(["Male", "Female"]),
            "hostel_resident": r["hostel_resident"], "scholarship": r["scholarship"],
            "fee_defaulter": r["fee_defaulter"], "evening_programme": r["evening_programme"],
            "admission_merit_pct": round(r["admission_merit_pct"], 1),
            "prior_marks_pct": round(r["prior_marks_pct"], 1),
            "mother_edu": r["mother_edu"], "father_edu": r["father_edu"],
            "s1_registered": int(r["sem1_courses_registered"]), "s1_passed": int(r["sem1_courses_passed"]),
            "s1_absent": int(r["sem1_courses_absent"]), "s1_gpa": gpa_form(1),
            "s2_registered": int(r["sem2_courses_registered"]) if later else np.nan,
            "s2_passed": int(r["sem2_courses_passed"]) if later else np.nan,
            "s2_absent": int(r["sem2_courses_absent"]) if later else np.nan,
            "s2_gpa": gpa_form(2) if later else np.nan,
        })
    return pd.DataFrame(rows)


def score_and_save(forms, term, is_demo):
    saved = 0
    for _, row in forms.iterrows():
        form = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        form["degree_level_key"] = "Undergraduate"
        result = predict_student(form, explain=False)
        save_record(form, result, term, is_demo)
        saved += 1
    return saved


# ===========================================================================
# SIDEBAR
# ===========================================================================
PAGES = ["Dashboard", "New Assessment", "Student Records", "Batch Assessment",
         "Cohort Analytics", "Model & Data Insights", "Grading Policy", "Help & About"]

with st.sidebar:
    st.markdown('<div class="brand"><div style="font-size:26px">🎓</div>'
                '<div class="t">EduPredict AI</div>'
                '<div class="s">Student Success Portal</div></div>', unsafe_allow_html=True)
    institution = st.text_input("Institution", value="Your University", key="institution")
    term = st.selectbox("Academic term", ["Fall 2026", "Spring 2026", "Fall 2025", "Spring 2027"],
                        key="term")
    st.markdown("---")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Office of Academic Affairs · Early Alert System")
    st.caption("Decision-support tool. Final decisions rest with the academic advisor.")

if not models_ready():
    topbar("EduPredict AI", "Models are not trained yet")
    st.error("Trained models were not found. Run these commands from the project folder, "
             "then reload this page:")
    st.code("python -m src.preprocessing\npython -m src.train\npython -m src.evaluate\n"
            "python -m src.explainability", language="bash")
    st.stop()

META = model_metadata()


# ===========================================================================
# PAGE: DASHBOARD
# ===========================================================================
def page_dashboard():
    topbar(f"{institution} - Student Success Dashboard",
           f"Early-alert overview for {term}. Risk estimates come from the trained prediction models.")
    records = load_records()

    if records.empty:
        st.markdown('<div class="note"><b>No student assessments yet.</b> Use <b>New Assessment</b> to '
                    'assess a student, <b>Batch Assessment</b> to upload a class list, or load a '
                    'sample cohort below to explore the portal.</div>', unsafe_allow_html=True)
        if st.button("Load sample cohort (80 demo students)", type="primary"):
            with st.spinner("Scoring sample students..."):
                score_and_save(make_demo_cohort(), term, True)
            st.rerun()
        return

    high = int((records["risk_level"] == "High").sum())
    mod = int((records["risk_level"] == "Moderate").sum())
    prob = int((records["standing"] == "Academic Probation").sum())
    open_cases = int(records["case_status"].isin(["New alert", "Advisor contacted",
                                                  "Intervention in progress"]).sum())
    c = st.columns(5)
    with c[0]: card("Students assessed", f"{len(records):,}", "In the register")
    with c[1]: card("High risk", f"{high}", f"{high / len(records):.0%} of assessed")
    with c[2]: card("Moderate risk", f"{mod}", f"{mod / len(records):.0%} of assessed")
    with c[3]: card("On academic probation", f"{prob}", "CGPA below minimum")
    with c[4]: card("Open cases", f"{open_cases}", "Need advisor follow-up")

    if records["is_demo"].any():
        st.caption("Includes demo records. Remove them from the Student Records page.")

    left, right = st.columns([1, 1.4])
    with left:
        section("Risk distribution")
        counts = records["risk_level"].value_counts().reindex(["High", "Moderate", "Low"]).fillna(0)
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.62,
                               marker=dict(colors=[RISK_COLORS[k] for k in counts.index]),
                               textinfo="label+percent"))
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        section("Risk by degree programme")
        grp = records.groupby(["program_group", "risk_level"]).size().reset_index(name="n")
        fig = px.bar(grp, y="program_group", x="n", color="risk_level", orientation="h",
                     color_discrete_map=RISK_COLORS,
                     category_orders={"risk_level": ["High", "Moderate", "Low"]},
                     labels={"program_group": "", "n": "Students", "risk_level": "Risk"})
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")

    section("Priority watch-list: highest dropout risk")
    top = records.sort_values("dropout_probability", ascending=False).head(10).copy()
    top["Risk %"] = (top["dropout_probability"] * 100).round(0).astype(int)
    st.dataframe(
        top[["student_id", "name", "programme", "cgpa", "Risk %", "risk_level", "standing", "case_status"]]
        .rename(columns={"student_id": "Reg. No", "name": "Student", "programme": "Programme",
                         "cgpa": "CGPA", "risk_level": "Risk", "standing": "Academic standing",
                         "case_status": "Case status"}),
        hide_index=True, width="stretch",
        column_config={"CGPA": st.column_config.NumberColumn(format="%.2f"),
                       "Risk %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})

    section("CGPA versus predicted dropout risk")
    fig = px.scatter(records, x="cgpa", y=records["dropout_probability"] * 100, color="risk_level",
                     color_discrete_map=RISK_COLORS, hover_data=["name", "programme"],
                     labels={"cgpa": "CGPA (4.0 scale)", "y": "Dropout probability (%)", "risk_level": "Risk"})
    fig.add_vline(x=2.0, line_dash="dash", line_color="#64748B",
                  annotation_text="Probation line (CGPA 2.0)")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")


# ===========================================================================
# PAGE: NEW ASSESSMENT
# ===========================================================================
PRESETS = {
    "Low risk": dict(f_age=19, f_merit=84.0, f_prior=86.0, f_fee=FEE_STATUS[0], f_schol=SCHOLARSHIPS[1],
                     f_resid="Day scholar", s1_reg=6, s1_pass=6, s1_abs=0, s1_gpa=3.4,
                     s2_reg=6, s2_pass=6, s2_abs=0, s2_gpa=3.5, f_father=EDU_OPTIONS[5], f_mother=EDU_OPTIONS[4]),
    "Moderate risk": dict(f_age=20, f_merit=68.0, f_prior=66.0, f_fee=FEE_STATUS[1], f_schol=SCHOLARSHIPS[0],
                          f_resid="Hostel resident", s1_reg=6, s1_pass=5, s1_abs=1, s1_gpa=2.1,
                          s2_reg=6, s2_pass=4, s2_abs=1, s2_gpa=1.9, f_father=EDU_OPTIONS[3], f_mother=EDU_OPTIONS[2]),
    "High risk": dict(f_age=22, f_merit=58.0, f_prior=56.0, f_fee=FEE_STATUS[2], f_schol=SCHOLARSHIPS[0],
                      f_resid="Hostel resident", s1_reg=6, s1_pass=2, s1_abs=2, s1_gpa=0.9,
                      s2_reg=5, s2_pass=1, s2_abs=3, s2_gpa=0.6, f_father=EDU_OPTIONS[2], f_mother=EDU_OPTIONS[1]),
}


def load_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def report_html(form, result, plan):
    rows = "".join(
        f"<tr><td>{a['priority']}</td><td>{a['category']}</td><td>{a['action']}</td>"
        f"<td>{a['owner']}</td><td>{a['timeline']}</td></tr>" for a in plan["actions"])
    drivers = "".join(f"<li>{d['factor']}</li>" for d in result["drivers"][:4] if d["impact"] > 0.02)
    return f"""<html><head><meta charset="utf-8"><title>Advisory Report</title>
<style>body{{font-family:Arial;margin:40px;color:#1f2937}}h1{{color:#0B2545}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #cbd5e1;padding:8px;font-size:13px;vertical-align:top}}
th{{background:#0B2545;color:white;text-align:left}}.box{{background:#f1f5f9;padding:12px;border-radius:8px}}</style></head>
<body><h1>Student Success Advisory Report</h1>
<p><b>{form.get('name') or '-'}</b> &nbsp;|&nbsp; Reg. No: {form.get('student_id') or '-'} &nbsp;|&nbsp;
{form.get('programme')} &nbsp;|&nbsp; {form.get('university')}</p>
<div class="box"><b>Stage:</b> {result['stage_title']}<br><b>Dropout probability:</b>
{result['dropout_probability']:.0%} ({result['risk_level']} risk)<br><b>CGPA:</b> {result['cgpa']:.2f}
({result['standing']['label']})</div>
<h3>Summary</h3><p>{plan['summary']}</p>
{'<h3>Main risk factors</h3><ul>' + drivers + '</ul>' if drivers else ''}
<h3>Recommended action plan</h3><table><tr><th>Priority</th><th>Area</th><th>Action</th><th>Owner</th><th>Timeline</th></tr>{rows}</table>
<p style="font-size:12px;color:#64748B">Generated by EduPredict AI on {datetime.now():%d %B %Y}. Decision-support estimate only;
final decisions rest with the academic advisor.</p></body></html>"""


def gauge(prob, bands):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"size": 44}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY, "thickness": 0.28},
               "steps": [{"range": [0, bands["low_below"] * 100], "color": "#BBF7D0"},
                         {"range": [bands["low_below"] * 100, bands["high_from"] * 100], "color": "#FDE68A"},
                         {"range": [bands["high_from"] * 100, 100], "color": "#FECACA"}]}))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0))
    return fig


def show_result(form, result, plan):
    color = RISK_COLORS[result["risk_level"]]
    section("Assessment result")
    c = st.columns([1.2, 1, 1, 1.3])
    with c[0]:
        st.plotly_chart(gauge(result["dropout_probability"], result["risk_bands"]), width="stretch")
        st.caption("Dropout probability. Green = low, amber = moderate, red = high risk band.")
    with c[1]:
        card("Risk level", pill(f"{result['risk_level']} risk", color), result["predicted_outcome"])
    with c[2]:
        card("CGPA", f"{result['cgpa']:.2f}", f"Grade {gpa_to_letter(result['cgpa'])} · 4.0 scale")
    with c[3]:
        tone = {"good": "#15803D", "watch": "#D97706", "alert": "#B91C1C"}[result["standing"]["tone"]]
        card("Academic standing", pill(result["standing"]["label"], tone), result["standing"]["detail"])

    st.markdown(f'<div class="note">{plan["summary"]}</div>', unsafe_allow_html=True)

    drivers = [d for d in result["drivers"] if d["impact"] > 0.01]
    left, right = st.columns([1, 1.25])
    with left:
        section("What is driving this risk")
        if drivers:
            ddf = pd.DataFrame(drivers[:6]).iloc[::-1]
            fig = px.bar(ddf, x=ddf["impact"] * 100, y="factor", orientation="h",
                         labels={"x": "Reduction in dropout probability if normal (pts)", "factor": ""})
            fig.update_traces(marker_color="#B91C1C")
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption("Each bar shows how many percentage points the risk would fall if that factor "
                       "matched a typical graduating student.")
        else:
            st.info("No single factor stands out as a risk driver.")
        if plan["strengths"]:
            section("Strengths")
            for s in plan["strengths"]:
                st.markdown(f"✅ {s}")
    with right:
        section("Recommended intervention plan")
        for a in plan["actions"]:
            st.markdown(
                f'<div class="action {a["priority"]}"><div class="h">{a["category"]} '
                f'<span style="font-weight:500;color:#64748B">· {a["priority"]} priority</span></div>'
                f'<div class="b">{a["action"]}</div>'
                f'<div class="m"><b>Owner:</b> {a["owner"]} &nbsp;·&nbsp; <b>Timeline:</b> {a["timeline"]}'
                f' &nbsp;·&nbsp; <i>{a["reason"]}</i></div></div>', unsafe_allow_html=True)

    st.download_button("⬇ Download advisory report (HTML)", report_html(form, result, plan),
                       file_name=f"advisory_{form.get('student_id') or 'student'}.html",
                       mime="text/html")


def page_assessment():
    topbar("New Student Assessment",
           "Enter the student's record. The system estimates dropout risk and prepares an advisory plan.")
    st.markdown('<div class="note">Quick demo: load a sample profile, then press <b>Run assessment</b>.</div>',
                unsafe_allow_html=True)
    b = st.columns(4)
    for col, name in zip(b, PRESETS):
        col.button(f"Load sample: {name}", on_click=load_preset, args=(name,), width="stretch")

    stage_label = st.radio("Prediction stage", list(STAGE_OPTIONS), horizontal=True, key="f_stage",
                           help="Early Warning uses Semester 1 only. Progress Review uses Semesters 1 and 2.")
    completed = STAGE_OPTIONS[stage_label]
    st.caption("Models are built for first-year students, when intervention is most effective. "
               "For senior students enter their first two semesters; results are indicative only.")

    with st.form("assessment"):
        t1, t2, t3 = st.tabs(["1 · Student & programme", "2 · Academic record", "3 · Financial & background"])
        with t1:
            c = st.columns(3)
            student_id = c[0].text_input("Registration No.", value="2026-CS-001", key="f_id")
            name = c[1].text_input("Student name", value="", key="f_name")
            gender = c[2].selectbox("Gender (record only, not used in prediction)",
                                    ["Male", "Female", "Other / not stated"], key="f_gender")
            c = st.columns(3)
            university = c[0].selectbox("University", UNIVERSITIES, key="f_uni")
            programme = c[1].selectbox("Programme", list(PROGRAMMES), key="f_prog")
            level_key = c[2].selectbox("Degree level", list(DEGREE_LEVELS),
                                       format_func=lambda k: DEGREE_LEVELS[k], key="f_level")
            c = st.columns(3)
            age = c[0].number_input("Age (years)", 16, 60, 20, key="f_age")
            resid = c[1].selectbox("Residence", ["Day scholar", "Hostel resident"], key="f_resid")
            timing = c[2].selectbox("Programme timing", ["Morning / regular", "Evening (self-finance)"],
                                    key="f_timing")
        with t2:
            st.markdown("**Semester 1**")
            c = st.columns(4)
            s1_reg = c[0].number_input("Courses registered", 0, 10, 6, key="s1_reg")
            s1_pass = c[1].number_input("Courses passed (D or above)", 0, 10, 5, key="s1_pass")
            s1_abs = c[2].number_input("Courses with attendance shortage (<75%)", 0, 10, 0, key="s1_abs")
            s1_gpa = c[3].number_input("Semester GPA (0.00 - 4.00)", 0.0, 4.0, 2.5, 0.01, key="s1_gpa")
            if completed >= 2:
                st.markdown("**Semester 2**")
                c = st.columns(4)
                s2_reg = c[0].number_input("Courses registered ", 0, 10, 6, key="s2_reg")
                s2_pass = c[1].number_input("Courses passed (D or above) ", 0, 10, 5, key="s2_pass")
                s2_abs = c[2].number_input("Courses with attendance shortage (<75%) ", 0, 10, 0, key="s2_abs")
                s2_gpa = c[3].number_input("Semester GPA (0.00 - 4.00) ", 0.0, 4.0, 2.5, 0.01, key="s2_gpa")
            else:
                s2_reg = s2_pass = s2_abs = s2_gpa = None
            st.caption("Attendance shortage means the student is below the 75% requirement and may be "
                       "barred from final examinations. A semester GPA counts failed courses as 0.00.")
        with t3:
            c = st.columns(3)
            merit = c[0].number_input("Admission merit aggregate (%)", 30.0, 100.0, 70.0, 0.5, key="f_merit")
            prior = c[1].number_input("Intermediate / A-level marks (%)", 30.0, 100.0, 70.0, 0.5, key="f_prior")
            schol = c[2].selectbox("Scholarship", SCHOLARSHIPS, key="f_schol")
            c = st.columns(3)
            fee = c[0].selectbox("Fee status", FEE_STATUS, key="f_fee")
            father = c[1].selectbox("Father's education", EDU_OPTIONS, key="f_father")
            mother = c[2].selectbox("Mother's education", EDU_OPTIONS, key="f_mother")
        save_flag = st.checkbox("Save this assessment to the student register", value=True)
        submitted = st.form_submit_button("Run assessment", type="primary")

    if submitted:
        errors = []
        if s1_pass > s1_reg: errors.append("Semester 1: courses passed cannot exceed courses registered.")
        if s1_abs > s1_reg: errors.append("Semester 1: attendance-shortage courses cannot exceed registered courses.")
        if s1_pass == 0 and s1_gpa > 0 and s1_reg > 0:
            errors.append("Semester 1: GPA must be 0.00 when no course was passed.")
        if completed >= 2:
            if s2_pass > s2_reg: errors.append("Semester 2: courses passed cannot exceed courses registered.")
            if s2_abs > s2_reg: errors.append("Semester 2: attendance-shortage courses cannot exceed registered courses.")
            if s2_pass == 0 and s2_gpa > 0 and s2_reg > 0:
                errors.append("Semester 2: GPA must be 0.00 when no course was passed.")
        if s1_reg == 0:
            errors.append("Semester 1: at least one course must be registered.")
        if errors:
            for e in errors:
                st.error(e)
            return

        form = {
            "student_id": student_id, "name": name or "Unnamed student", "university": university,
            "programme": programme, "program_group": PROGRAMMES[programme],
            "degree_level": level_key, "degree_level_key": level_key,
            "current_semester": completed, "age": age, "gender": gender,
            "hostel_resident": 1 if resid == "Hostel resident" else 0,
            "scholarship": 0 if schol == "None" else 1,
            "fee_defaulter": 0 if fee == FEE_STATUS[0] else 1,
            "evening_programme": 1 if timing.startswith("Evening") else 0,
            "admission_merit_pct": merit, "prior_marks_pct": prior,
            "mother_edu": edu_code(mother), "father_edu": edu_code(father),
            "s1_registered": s1_reg, "s1_passed": s1_pass, "s1_absent": s1_abs, "s1_gpa": s1_gpa,
            "s2_registered": s2_reg, "s2_passed": s2_pass, "s2_absent": s2_abs, "s2_gpa": s2_gpa,
        }
        with st.spinner("Analysing student record..."):
            result = predict_student(form)
            plan = generate_recommendations(form, result)
        if save_flag:
            save_record(form, result, term)
        st.session_state["last_assessment"] = (form, result, plan, save_flag)

    if "last_assessment" in st.session_state:
        form, result, plan, saved = st.session_state["last_assessment"]
        if saved:
            st.success("Assessment saved to the student register.")
        show_result(form, result, plan)


# ===========================================================================
# PAGE: STUDENT RECORDS
# ===========================================================================
def page_records():
    topbar("Student Records & Case Management",
           "Track every flagged student from alert to resolution.")
    records = load_records()
    if records.empty:
        st.info("No records yet. Run an assessment or load the sample cohort from the Dashboard.")
        return

    f = st.columns(4)
    risk = f[0].multiselect("Risk level", ["High", "Moderate", "Low"], default=["High", "Moderate"])
    status = f[1].multiselect("Case status", CASE_STATUSES)
    groups = f[2].multiselect("Programme group", sorted(records["program_group"].dropna().unique()))
    search = f[3].text_input("Search name / Reg. No.")
    view = records.copy()
    if risk: view = view[view["risk_level"].isin(risk)]
    if status: view = view[view["case_status"].isin(status)]
    if groups: view = view[view["program_group"].isin(groups)]
    if search:
        mask = view["name"].str.contains(search, case=False, na=False) | \
               view["student_id"].astype(str).str.contains(search, case=False, na=False)
        view = view[mask]

    view = view.assign(**{"Risk %": (view["dropout_probability"] * 100).round(0).astype(int)})
    st.dataframe(
        view[["id", "student_id", "name", "university", "programme", "term", "cgpa", "Risk %",
              "risk_level", "standing", "case_status", "assessed_at"]]
        .rename(columns={"id": "Case", "student_id": "Reg. No", "name": "Student", "university": "University",
                         "programme": "Programme", "term": "Term", "cgpa": "CGPA", "risk_level": "Risk",
                         "standing": "Standing", "case_status": "Status", "assessed_at": "Assessed"}),
        hide_index=True, width="stretch", height=380,
        column_config={"CGPA": st.column_config.NumberColumn(format="%.2f"),
                       "Risk %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})
    st.download_button("⬇ Export filtered list (CSV)", view.drop(columns=["form_json"]).to_csv(index=False),
                       file_name="student_risk_register.csv", mime="text/csv")

    section("Update a case")
    if view.empty:
        return
    labels = {int(r.id): f"Case {r.id} · {r.name} ({r.student_id}) · {r.risk_level} risk"
              for r in view.itertuples()}
    case_id = st.selectbox("Select case", list(labels), format_func=lambda i: labels[i])
    current = records[records["id"] == case_id].iloc[0]
    c = st.columns([1, 2])
    new_status = c[0].selectbox("Case status", CASE_STATUSES, index=CASE_STATUSES.index(current["case_status"])
                                if current["case_status"] in CASE_STATUSES else 0)
    notes = c[1].text_area("Advisor notes", value=current["advisor_notes"] or "", height=100)
    b = st.columns([1, 1, 3])
    if b[0].button("Save case update", type="primary"):
        update_case(case_id, new_status, notes)
        st.success("Case updated.")
        st.rerun()
    if b[1].button("Remove this record"):
        delete_records("id=?", (int(case_id),))
        st.rerun()
    if records["is_demo"].any():
        st.markdown("---")
        if st.button("Remove all demo records"):
            delete_records("is_demo=1")
            st.rerun()


# ===========================================================================
# PAGE: BATCH ASSESSMENT
# ===========================================================================
def batch_template():
    demo = make_demo_cohort(5, seed=3)
    return demo[FORM_COLUMNS]


def page_batch():
    topbar("Batch Assessment",
           "Upload a class or department list and score every student at once.")
    c = st.columns([1, 3])
    c[0].download_button("⬇ Download CSV template", batch_template().to_csv(index=False),
                         file_name="edupredict_batch_template.csv", mime="text/csv")
    c[1].markdown('<div class="note">Required columns: <b>' + ", ".join(REQUIRED_FORM) +
                  "</b>. Leave Semester 2 columns empty for students assessed after Semester 1. "
                  "Use 1 / 0 for yes / no fields. Education codes: 0 none, 1 primary/middle, 2 matric, "
                  "3 intermediate, 4 bachelor's, 5 master's/PhD.</div>", unsafe_allow_html=True)

    upload = st.file_uploader("Upload student list (CSV or Excel)", type=["csv", "xlsx"])
    if upload is None:
        return
    df = pd.read_csv(upload) if upload.name.endswith(".csv") else pd.read_excel(upload)
    missing = [c for c in REQUIRED_FORM if c not in df.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return
    for col in FORM_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    unknown = set(df["program_group"].dropna()) - set(GROUP_REPRESENTATIVE)
    if unknown:
        st.error("Unknown program_group values: " + ", ".join(sorted(map(str, unknown))) +
                 ". Allowed: " + ", ".join(GROUP_REPRESENTATIVE))
        return
    with st.spinner("Scoring..."):
        scored = predict_batch(df)
    scored["Risk %"] = (scored["dropout_probability"] * 100).round(0)
    c = st.columns(4)
    with c[0]: card("Students scored", f"{len(scored):,}")
    with c[1]: card("High risk", f"{(scored['risk_level'] == 'High').sum()}")
    with c[2]: card("Moderate risk", f"{(scored['risk_level'] == 'Moderate').sum()}")
    with c[3]: card("Low risk", f"{(scored['risk_level'] == 'Low').sum()}")
    show = scored.sort_values("dropout_probability", ascending=False)
    cols = [c for c in ["student_id", "name", "programme", "program_group", "stage", "cgpa", "Risk %", "risk_level"]
            if c in show.columns]
    st.dataframe(show[cols], hide_index=True, width="stretch", height=380,
                 column_config={"cgpa": st.column_config.NumberColumn("CGPA", format="%.2f"),
                                "Risk %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})
    b = st.columns([1, 1, 3])
    b[0].download_button("⬇ Download results (CSV)", scored.to_csv(index=False),
                         file_name="batch_risk_results.csv", mime="text/csv")
    if b[1].button("Save all to register", type="primary"):
        with st.spinner("Saving..."):
            n = score_and_save(df, term, False)
        st.success(f"{n} students saved to the register.")


# ===========================================================================
# PAGE: COHORT ANALYTICS
# ===========================================================================
def stacked_rate(df, by, title):
    t = df.groupby([by, "Status"]).size().reset_index(name="n")
    t["share"] = t["n"] / t.groupby(by)["n"].transform("sum") * 100
    fig = px.bar(t, y=by, x="share", color="Status", orientation="h", title=title,
                 color_discrete_map={"Graduated": "#15803D", "Dropped": "#B91C1C", "Enrolled": "#94A3B8"},
                 labels={"share": "% of students", by: ""})
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), legend_title_text="")
    return fig


def page_analytics():
    topbar("Cohort Analytics", "Outcome patterns across universities, programmes and funding types.")
    ref = reference_cohort()
    if ref.empty:
        st.warning("Reference cohort file not found (data/raw/pakistan_candidate.xlsx).")
        return
    st.markdown('<div class="warn"><b>Data note.</b> These charts describe the Pakistani reference file '
                '(pakistan_candidate.xlsx). Its outcomes show almost no relationship with GPA, funding or '
                'programme, so treat it as an illustrative dataset rather than evidence about real universities. '
                'See <i>Model &amp; Data Insights</i>.</div>', unsafe_allow_html=True)
    done = ref[ref["Status"].isin(["Graduated", "Dropped"])]
    c = st.columns(4)
    with c[0]: card("Reference records", f"{len(ref):,}")
    with c[1]: card("Graduation rate", f"{(done['Status'] == 'Graduated').mean():.0%}", "Of completed outcomes")
    with c[2]: card("Dropout rate", f"{(done['Status'] == 'Dropped').mean():.0%}", "Of completed outcomes")
    with c[3]: card("Still enrolled", f"{(ref['Status'] == 'Enrolled').mean():.0%}")

    t1, t2, t3, t4 = st.tabs(["By university", "By programme", "By funding & support", "By city"])
    with t1: st.plotly_chart(stacked_rate(ref, "University", "Outcome by university"), width="stretch")
    with t2: st.plotly_chart(stacked_rate(ref, "Program", "Outcome by programme"), width="stretch")
    with t3:
        a, b = st.columns(2)
        a.plotly_chart(stacked_rate(ref, "FundingType", "By university funding type"), width="stretch")
        ref2 = ref.assign(Hostel=ref["Hostel"].map({"Yes": "Hostel", "No": "Day scholar"}))
        b.plotly_chart(stacked_rate(ref2, "Hostel", "By residence"), width="stretch")
    with t4: st.plotly_chart(stacked_rate(ref, "City", "Outcome by city"), width="stretch")

    records = load_records()
    if not records.empty:
        section("Institution register: average dropout risk by programme")
        g = records.groupby("program_group").agg(students=("id", "count"),
                                                 avg_risk=("dropout_probability", "mean"),
                                                 avg_cgpa=("cgpa", "mean")).reset_index()
        fig = px.bar(g.sort_values("avg_risk"), x=g["avg_risk"] * 100, y="program_group", orientation="h",
                     labels={"x": "Average dropout probability (%)", "program_group": ""},
                     hover_data=["students", "avg_cgpa"])
        fig.update_traces(marker_color=GREEN)
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")


# ===========================================================================
# PAGE: MODEL & DATA INSIGHTS
# ===========================================================================
def page_models():
    topbar("Model & Data Insights", "How the prediction models were built, tested and what they can be trusted for.")
    c = st.columns(4)
    e, l = META["early_warning"], META["later_stage"]
    with c[0]: card("Early Warning ROC-AUC", f"{e['test_metrics']['ROC-AUC']:.3f}", e["selected_model"])
    with c[1]: card("Progress Review ROC-AUC", f"{l['test_metrics']['ROC-AUC']:.3f}", l["selected_model"])
    with c[2]: card("Dropouts caught (recall)", f"{l['test_metrics']['Dropout Recall']:.0%}", "Progress Review stage")
    with c[3]: card("Training records", f"{e['training_records']:,}",
                    " + ".join(f"{k} {v:,}" for k, v in e["training_by_source"].items()))
    st.caption("Headline metrics are measured on the untouched Portuguese test records, the only records "
               "whose outcomes can be predicted from their features.")

    t1, t2, t3, t4 = st.tabs(["Model comparison", "Charts", "Data sources", "Limitations"])
    with t1:
        for key, meta in (("early_warning", e), ("later_stage", l)):
            section(meta["title"])
            cmp_df = read_csv(REPORTS / f"{key}_model_comparison.csv")
            if not cmp_df.empty:
                st.dataframe(cmp_df.drop(columns=["Stage"]).round(4), hide_index=True, width="stretch")
            st.caption(f"Selected: **{meta['selected_model']}** (highest cross-validated ROC-AUC). "
                       f"Decision threshold {meta['decision_threshold']:.2f}; risk bands: Low < "
                       f"{meta['risk_bands']['low_below']:.0%}, High ≥ {meta['risk_bands']['high_from']:.0%}.")
    with t2:
        stage = st.radio("Stage", ["early_warning", "later_stage"], horizontal=True,
                         format_func=lambda k: META[k]["title"])
        cols = st.columns(2)
        for i, (name, cap) in enumerate([("roc_curve", "ROC curve"), ("confusion_matrix", "Confusion matrix"),
                                         ("feature_importance", "Feature importance"),
                                         ("calibration", "Probability calibration")]):
            path = FIGURES / f"{stage}_{name}.png"
            if path.exists():
                cols[i % 2].image(str(path), caption=cap)
    with t3:
        q = json_quality()
        if q:
            st.markdown(f"""
**Portuguese records (UCI, id 697):** {q['records_by_source'].get('Portugal', 0):,} students with a final
outcome, rich semester-level data. Converted to Pakistani vocabulary: grades 0-20 → 4.0 GPA, courses
enrolled/approved → registered/passed, exams missed → attendance shortage.

**Pakistani records (pakistan_candidate.xlsx):** {q['pakistan_cleaning']['clean_rows']:,} rows after cleaning
({q['pakistan_cleaning']['exact_duplicate_rows_removed']} exact duplicates and
{q['pakistan_cleaning']['dirty_labels_fixed']} malformed label removed; {q['pakistan_cleaning']['duplicate_student_ids']}
reused student IDs noted). {q['records_by_source'].get('Pakistan', 0):,} have a final outcome.
""")
        ab = read_csv(REPORTS / "data_source_ablation.csv")
        if not ab.empty:
            section("Does adding the Pakistani file improve the model?")
            st.dataframe(ab.round(4), hide_index=True, width="stretch")
            st.markdown('<div class="note">A Pakistan-only model scores about <b>0.50 ROC-AUC</b> '
                        '(a coin flip): in that file GPA, funding, hostel and programme do not relate to '
                        'whether a student graduated or dropped out. It is therefore included in training '
                        'with a small weight, and the headline accuracy is measured on the data that carries '
                        'real signal.</div>', unsafe_allow_html=True)
    with t4:
        st.markdown("""
- The relationships between academic progress and dropout were **learned mainly from Portuguese
  students** and expressed in Pakistani terms. They are plausible but **not validated on Pakistani outcomes**.
- For deployment, add your university's real historical records (`data/raw/university_records.csv`) and
  retrain; the pipeline then learns directly from your own students.
- Gender is recorded but **not used** in prediction, to avoid gender-based risk scoring.
- The models cover the first two semesters. Results for senior students are indicative only.
- Predictions support, and never replace, the judgement of the academic advisor.
""")


def json_quality():
    path = PROCESSED / "data_quality_report.json"
    return json.loads(path.read_text()) if path.exists() else None


# ===========================================================================
# PAGE: GRADING POLICY
# ===========================================================================
def page_grading():
    topbar("Grading Policy & GPA Tools", "Standard 4.0 scale used by HEC-recognised Pakistani universities.")
    st.markdown('<div class="note">Grade boundaries differ slightly between universities. The values below '
                'are defined in <code>src/pakistan_grading.py</code> and can be adjusted to match your '
                'university\'s rules.</div>', unsafe_allow_html=True)
    a, b = st.columns([1.1, 1])
    with a:
        section("Grading scale")
        st.dataframe(pd.DataFrame(GRADE_TABLE, columns=["Minimum %", "Letter", "Grade points", "Descriptor"]),
                     hide_index=True, width="stretch")
    with b:
        section("Academic standing rules")
        st.dataframe(pd.DataFrame([
            ["Minimum CGPA - undergraduate", f"{MIN_CGPA['Undergraduate']:.2f}"],
            ["Minimum CGPA - MS / MPhil / PhD", f"{MIN_CGPA['Graduate']:.2f}"],
            ["Dean's Honour Roll (semester GPA)", f"{DEANS_LIST_GPA:.2f}"],
            ["Minimum attendance for final exams", f"{ATTENDANCE_MIN}%"],
            ["Normal semester load", "4 - 6 courses (12 - 18 credit hours)"],
        ], columns=["Rule", "Value"]), hide_index=True, width="stretch")
        pct = st.number_input("Convert marks (%) to grade", 0.0, 100.0, 72.0, 0.5)
        letter, points, desc = percentage_to_grade(pct)
        st.markdown(f"**{pct:.1f}%** → **{letter}** ({points:.2f} grade points, {desc})")

    section("Semester GPA calculator")
    st.caption("Enter each course with its credit hours and percentage marks.")
    base = pd.DataFrame({"Course": ["Programming Fundamentals", "Calculus", "English Composition",
                                     "Islamic Studies", "Physics"],
                         "Credit hours": [4, 3, 3, 2, 3], "Marks %": [78.0, 64.0, 71.0, 82.0, 55.0]})
    edited = st.data_editor(base, num_rows="dynamic", width="stretch", hide_index=True)
    valid = edited.dropna(subset=["Credit hours", "Marks %"])
    if not valid.empty and valid["Credit hours"].sum() > 0:
        pts = valid["Marks %"].apply(lambda m: percentage_to_grade(m)[1])
        gpa = float((pts * valid["Credit hours"]).sum() / valid["Credit hours"].sum())
        c = st.columns(3)
        with c[0]: card("Semester GPA", f"{gpa:.2f}", f"Grade {gpa_to_letter(gpa)}")
        with c[1]: card("Credit hours", f"{int(valid['Credit hours'].sum())}")
        with c[2]: card("Courses failed", f"{int((pts == 0).sum())}", "Below 50%")


# ===========================================================================
# PAGE: HELP
# ===========================================================================
def page_help():
    topbar("Help & About", "How to use the portal and how it works.")
    st.markdown("""
### Workflow
1. **New Assessment**: enter a student's record (or use **Batch Assessment** for a whole class).
2. Review the **risk level**, the **factors driving the risk** and the **intervention plan**.
3. Track follow-up in **Student Records** by moving each case from *New alert* to *Resolved*.
4. Use **Dashboard** and **Cohort Analytics** to see patterns across programmes.

### How a prediction is made
The student's record is converted to the model format, and a stacked ensemble (logistic regression,
gradient boosting and random forest) estimates the probability of dropout. Risk bands come from the
model's out-of-fold predictions. Recommendations follow rules written around Pakistani university
processes: probation, attendance condonation, fee instalments, HEC / Ehsaas / PEEF scholarships,
counselling and parent engagement.

### Retraining on your university's data
Place your historical records in `data/raw/university_records.csv` (same columns as the batch
template, plus an `outcome` column: Graduated / Dropped Out / Enrolled), then run
`python -m src.preprocessing` and `python -m src.train`.
""")


# ===========================================================================
# ROUTER
# ===========================================================================
{"Dashboard": page_dashboard, "New Assessment": page_assessment,
 "Student Records": page_records, "Batch Assessment": page_batch,
 "Cohort Analytics": page_analytics, "Model & Data Insights": page_models,
 "Grading Policy": page_grading, "Help & About": page_help}[page]()

st.markdown('<div style="text-align:center;color:#94A3B8;font-size:12px;margin-top:40px">'
            f'EduPredict AI · {institution} · Decision-support only</div>', unsafe_allow_html=True)
