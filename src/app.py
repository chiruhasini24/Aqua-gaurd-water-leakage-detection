from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "leakage_model.joblib"
FEATURES = ["flow_rate_lpm", "pressure_bar", "previous_flow_rate_lpm",
            "usage_duration_min", "hour", "day_of_week"]

st.set_page_config(page_title="AquaGuard | Smart Water Analytics", page_icon="💧", layout="wide")

st.markdown("""
<style>

/* Your existing CSS */

/* Fix input labels */
[data-testid="stWidgetLabel"] p {
    color: #29485A !important;
}

/* Fix input backgrounds */
div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    color: #183247 !important;
}


@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
.stApp{background:linear-gradient(145deg,#F3FAFB,#EAF4F6 55%,#F8FBFC);color:#183247}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
[data-testid="stHeader"]{background:rgba(243,250,251,.9)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#102A43,#17506A)}
[data-testid="stSidebar"] *{color:#F2FAFC!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#D5EAF0!important}
.block-container{padding-top:2rem;max-width:1440px}
.hero{background:linear-gradient(115deg,#102A43,#174D68 58%,#0D827F);padding:2rem 2.2rem;border-radius:24px;color:white;box-shadow:0 14px 35px #102a4320;margin-bottom:1.2rem}
.hero-kicker{color:#A8E8DE;font-size:.78rem;letter-spacing:.16em;text-transform:uppercase;font-weight:800}
.hero h1{color:white!important;font-family:Manrope,sans-serif;font-size:2.35rem;margin:.35rem 0;font-weight:800}
.hero p{color:#E0F0F4;font-size:1rem;margin:0}
.metric-card{background:white;border:1px solid #DCE8ED;border-radius:18px;padding:1rem 1.15rem;box-shadow:0 5px 18px #173f5f0d;min-height:108px}
.metric-label{color:#6B8492;font-size:.8rem;font-weight:700}
.metric-value{color:#173F5F;font-family:Manrope,sans-serif;font-size:1.6rem;font-weight:800;margin-top:.25rem}
.metric-note{color:#8297A2;font-size:.75rem}
.section-title{color:#173F5F;font-family:Manrope,sans-serif;font-weight:800;font-size:1.15rem}
div[data-testid="stTabs"] button{color:#547080;font-weight:700}
div[data-testid="stTabs"] button[aria-selected="true"]{color:#087F79;border-bottom:3px solid #12A89D}
.stButton>button,.stDownloadButton>button{background:linear-gradient(100deg,#0B827D,#12A89D);color:white;border:0;border-radius:11px;font-weight:700;padding:.6rem 1rem}
.stButton>button:hover,.stDownloadButton>button:hover{background:#086D69;color:white;border:0}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div{border-radius:10px;background:white}
[data-testid="stAlert"]{border-radius:14px}
.panel{background:white;border:1px solid #DCE8ED;border-radius:18px;padding:1.1rem 1.25rem}
.small-muted{color:#6B8492;font-size:.88rem}
div[data-testid="stFileUploader"]{background:white;border:1px dashed #9BBFC8;border-radius:14px;padding:.8rem}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("# 💧 AquaGuard")
    st.markdown("### WATER INTELLIGENCE")
    st.markdown("---")
    st.markdown("**Project workspace**")
    st.markdown("Machine-learning based leakage pattern detection.")
    st.markdown("---")
    st.markdown("**Model:** Random Forest Classifier")
    st.markdown("**Mode:** Software prototype")
    st.caption("Academic demonstration • Synthetic sample data")

st.markdown("""
<div class="hero"><div class="hero-kicker">SMART WATER MONITORING · ML ANALYTICS</div>
<h1>💧 AquaGuard</h1>
<p>Understand pipeline readings. Identify unusual patterns. Support smarter water conservation.</p></div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/train_model.py` in the project terminal.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, features = bundle["model"], bundle["features"]

cols = st.columns(3)
for col, label, value, note in [
    (cols[0],"PREDICTION ENGINE","Ready","Trained Random Forest model"),
    (cols[1],"INPUT VARIABLES",str(len(features)),"Pipeline reading features"),
    (cols[2],"DETECTION OUTPUT","2 classes","Normal / Potential leakage")]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)

st.write("")
st.markdown('<div class="section-title">Monitoring workspace</div>',unsafe_allow_html=True)
tab1,tab2,tab3=st.tabs(["🔎  Single reading","📂  CSV analysis","🧠  Model information"])

with tab1:
    st.markdown("#### Check an individual pipeline reading")
    st.markdown('<p class="small-muted">Enter observed values and ask the trained model to classify the pattern.</p>',unsafe_allow_html=True)
    c1,c2,c3=st.columns(3)
    with c1:
        flow=st.number_input("Current flow rate (L/min)",0.0,100.0,9.0,0.5)
        pressure=st.number_input("Current pressure (bar)",0.0,10.0,2.2,0.1)
    with c2:
        previous=st.number_input("Previous flow rate (L/min)",0.0,100.0,8.0,0.5)
        duration=st.number_input("Usage duration (minutes)",0.0,1440.0,20.0,1.0)
    with c3:
        hour=st.slider("Hour of day",0,23,10)
        names=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        day=st.selectbox("Day of week",range(7),format_func=lambda x:names[x])
    if st.button("Run leakage analysis",type="primary"):
        row=pd.DataFrame([{"flow_rate_lpm":flow,"pressure_bar":pressure,
            "previous_flow_rate_lpm":previous,"usage_duration_min":duration,
            "hour":hour,"day_of_week":day}],columns=features)
        score=float(model.predict_proba(row)[0,1])
        if score>=.5:
            st.error(f"⚠️ Potential leakage pattern detected · Model score: {score:.1%}")
        else:
            st.success(f"✓ No leakage pattern detected by the model · Model score: {score:.1%}")
        st.caption("This score is a model estimate, not proof of a physical leak. Verify suspicious readings with appropriate measurements and inspection.")

with tab2:
    st.markdown("#### Analyze multiple readings")
    st.markdown('<p class="small-muted">Upload a CSV with the six input columns. A sample file is available in the project’s <code>data</code> folder.</p>',unsafe_allow_html=True)
    uploaded=st.file_uploader("Choose a readings CSV file",type=["csv"])
    if uploaded is not None:
        try:
            incoming=pd.read_csv(uploaded)
            missing=[x for x in FEATURES if x not in incoming.columns]
            if missing:
                st.error("Missing required columns: "+", ".join(missing))
            else:
                inputs=incoming[FEATURES].apply(pd.to_numeric,errors="coerce")
                if inputs.isna().any().any():
                    st.error("Some required values are missing or non-numeric. Clean the CSV and upload again.")
                else:
                    scores=model.predict_proba(inputs[features])[:,1]
                    incoming["leakage_prediction"]=["Potential leakage" if p>=.5 else "Normal" for p in scores]
                    incoming["model_score"]=scores.round(4)
                    a,b,c=st.columns(3)
                    a.metric("Readings analyzed",len(incoming))
                    b.metric("Potential leakage patterns",int((incoming.leakage_prediction=="Potential leakage").sum()))
                    c.metric("Normal patterns",int((incoming.leakage_prediction=="Normal").sum()))
                    st.dataframe(incoming,use_container_width=True,hide_index=True)
                    st.download_button("⬇ Download prediction results",incoming.to_csv(index=False).encode("utf-8"),"aquaguard_predictions.csv","text/csv")
        except Exception as exc:
            st.error(f"Could not read this file: {exc}")

with tab3:
    st.markdown("#### How the prediction model works")
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="panel"><b>Algorithm</b><h3 style="color:#0B827D">Random Forest</h3><p class="small-muted">An ensemble method that combines multiple decision trees to classify input readings.</p></div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><b>Output classes</b><h3 style="color:#0B827D">Normal / Potential leakage</h3><p class="small-muted">The application displays the predicted class and model score for the potential-leakage class.</p></div>',unsafe_allow_html=True)
    st.write("")
    st.markdown("**Input features**")
    info=pd.DataFrame({"Feature":FEATURES,"Meaning":[
        "Current water flow rate in litres per minute","Current pipeline pressure in bar",
        "Previous water flow rate in litres per minute","Duration of observed usage interval in minutes",
        "Hour of day (0–23)","Day number (0 = Monday, 6 = Sunday)"]})
    st.dataframe(info,use_container_width=True,hide_index=True)
    st.warning("Dataset limitation: the bundled training data is synthetic and computer-generated for demonstrating the ML workflow. Real-world use requires representative labelled pipeline readings and field validation. This software-only prototype does not connect to sensors or determine the physical location or severity of a leak.")

st.markdown("---")
st.markdown('<p class="small-muted" style="text-align:center">AquaGuard · Academic ML prototype · Built for water conservation awareness</p>',unsafe_allow_html=True)
