# ================================================================
# AI Sustainability Score for Products
# app.py — Complete Fixed Dashboard
# SDG-12: Responsible Consumption and Production
# ================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from utils.data_loader  import load_dataset
from utils.score_engine import compute_score, MATERIAL_ECO, PACKAGING_ECO, CERT_BONUS, TRANSPORT_ECO
from agents.sustainability_agents import AgentOrchestrator

st.set_page_config(
    page_title="AI Sustainability Score",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background-color: #0d1117; }
section[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #21262d; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
.kpi-card { background:#161b22; border:1px solid #21262d; border-radius:12px; padding:20px 16px; text-align:center; margin-bottom:4px; }
.kpi-val  { font-size:2rem; font-weight:700; margin:6px 0 2px; line-height:1; }
.kpi-lbl  { font-size:0.72rem; color:#8b949e; text-transform:uppercase; letter-spacing:0.08em; margin-top:4px; }
.kpi-sub  { font-size:0.78rem; margin-top:6px; color:#484f58; }
.green { color:#3fb950; } .teal { color:#39d0d8; } .yellow { color:#d29922; }
.red   { color:#f85149; } .blue  { color:#58a6ff; } .purple{ color:#bc8cff; }
.sec-hdr { font-size:0.75rem; font-weight:600; text-transform:uppercase; letter-spacing:0.1em; color:#8b949e; padding:14px 0 8px; border-bottom:1px solid #21262d; margin-bottom:12px; }
.page-title { font-size:1.8rem; font-weight:700; color:#e6edf3; margin-bottom:2px; }
.page-sub   { font-size:0.88rem; color:#8b949e; margin-bottom:16px; }
.hdivider   { border:none; border-top:1px solid #21262d; margin:16px 0; }
.score-hero { background:#161b22; border:1px solid #21262d; border-radius:14px; padding:24px; text-align:center; margin-bottom:12px; }
.score-num  { font-size:4rem; font-weight:800; line-height:1; margin:8px 0; }
.score-label{ display:inline-block; padding:4px 14px; border-radius:20px; font-size:0.85rem; font-weight:600; margin-top:8px; }
.badge-hs { background:#0d2119; color:#3fb950; border:1px solid #1a4731; }
.badge-s  { background:#0d1e2d; color:#39d0d8; border:1px solid #1a3a4d; }
.badge-m  { background:#2d1f0e; color:#d29922; border:1px solid #4d3510; }
.badge-u  { background:#2d1217; color:#f85149; border:1px solid #4d1f23; }
.issue-c { background:#1f1015; border-left:3px solid #f85149; border-radius:0 8px 8px 0; padding:10px 14px; margin:6px 0; }
.issue-h { background:#1f1a0e; border-left:3px solid #d29922; border-radius:0 8px 8px 0; padding:10px 14px; margin:6px 0; }
.issue-m { background:#0e1520; border-left:3px solid #58a6ff; border-radius:0 8px 8px 0; padding:10px 14px; margin:6px 0; }
.strength{ background:#0d1f14; border-left:3px solid #3fb950; border-radius:0 8px 8px 0; padding:10px 14px; margin:6px 0; }
.issue-title  { font-weight:600; font-size:0.85rem; margin-bottom:2px; }
.issue-detail { font-size:0.8rem; color:#8b949e; }
.issue-pts    { font-size:0.75rem; margin-top:3px; }
.rec-card { background:#161b22; border:1px solid #21262d; border-radius:10px; padding:14px 16px; margin:8px 0; }
.rec-high   { border-left:4px solid #f85149; }
.rec-medium { border-left:4px solid #d29922; }
.rec-low    { border-left:4px solid #58a6ff; }
.rec-title  { font-weight:600; color:#e6edf3; font-size:0.88rem; margin-bottom:4px; }
.rec-why    { color:#8b949e; font-size:0.8rem; margin:4px 0; }
.rec-gain   { font-size:0.8rem; color:#3fb950; margin-top:4px; }
.rec-sdg    { font-size:0.75rem; color:#58a6ff; margin-top:2px; }
.impact-pill-h { background:#2d1217; color:#f85149; border-radius:4px; padding:1px 7px; font-size:0.72rem; font-weight:600; }
.impact-pill-m { background:#2d2010; color:#d29922; border-radius:4px; padding:1px 7px; font-size:0.72rem; font-weight:600; }
.impact-pill-l { background:#0e1a2d; color:#58a6ff; border-radius:4px; padding:1px 7px; font-size:0.72rem; font-weight:600; }
.dec-buy     { background:#0a1f12; border:1px solid #1a4731; border-radius:12px; padding:20px; text-align:center; }
.dec-consider{ background:#0a1422; border:1px solid #1a3050; border-radius:12px; padding:20px; text-align:center; }
.dec-caution { background:#1f1608; border:1px solid #4d3510; border-radius:12px; padding:20px; text-align:center; }
.dec-avoid   { background:#1f0a0c; border:1px solid #4d1f23; border-radius:12px; padding:20px; text-align:center; }
.dec-word    { font-size:2rem; font-weight:800; margin:8px 0 6px; }
.dec-reason  { font-size:0.85rem; opacity:0.85; }
.info-card   { background:#161b22; border:1px solid #21262d; border-radius:10px; padding:16px; margin-bottom:8px; }
.info-row    { display:flex; justify-content:space-between; align-items:center; padding:5px 0; border-bottom:1px solid #21262d; }
.info-row:last-child { border-bottom:none; }
.info-key { color:#8b949e; font-size:0.82rem; }
.info-val { color:#e6edf3; font-size:0.82rem; font-weight:600; }
.sdg-ok  { background:#0d2119; color:#3fb950; border:1px solid #1a4731; border-radius:20px; padding:3px 12px; font-size:0.78rem; display:inline-block; margin:3px 2px; }
.sdg-no  { background:#2d1217; color:#f85149; border:1px solid #4d1f23; border-radius:20px; padding:3px 12px; font-size:0.78rem; display:inline-block; margin:3px 2px; }
.pipe-step { background:#161b22; border:1px solid #21262d; border-radius:8px; padding:10px 16px; font-size:0.82rem; color:#c9d1d9; display:inline-flex; align-items:center; gap:8px; margin:3px; }
.summary-box  { background:#161b22; border:1px solid #21262d; border-radius:10px; padding:16px; margin-top:12px; }
.summary-text { color:#c9d1d9; font-size:0.88rem; line-height:1.6; }
.summary-ts   { color:#484f58; font-size:0.75rem; margin-top:8px; }
</style>
""", unsafe_allow_html=True)


with st.spinner("Loading 2,30,000 row dataset..."):
    df = load_dataset()

orchestrator = AgentOrchestrator()


def score_badge(label):
    cls = {"Highly Sustainable":"badge-hs","Sustainable":"badge-s",
           "Moderate":"badge-m","Unsustainable":"badge-u"}.get(label,"badge-m")
    return f'<span class="score-label {cls}">{label}</span>'

def score_color(score):
    if score >= 75: return "#3fb950"
    elif score >= 55: return "#39d0d8"
    elif score >= 35: return "#d29922"
    return "#f85149"

def pc():
    return dict(paper_bgcolor="#161b22", plot_bgcolor="#161b22",
                font=dict(color="#c9d1d9", size=12),
                margin=dict(t=30,b=10,l=10,r=10))


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 0 16px">
      <div style="font-size:1.1rem;font-weight:700;color:#e6edf3">🌿 AI Sustainability</div>
      <div style="font-size:0.75rem;color:#8b949e;margin-top:2px">SDG-12 · Responsible Consumption</div>
    </div>""", unsafe_allow_html=True)

    page = st.radio("", [
        "🏠  Home Dashboard",
        "🔍  Product Analyzer",
        "📊  EDA & Insights",
        "🤖  Agentic AI System",
        "📋  Dataset Explorer",
    ], label_visibility="collapsed")

    st.markdown("<hr style='border-color:#21262d;margin:14px 0'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.8rem;line-height:2.2">
      <span style="color:#8b949e">Dataset</span>
      <span style="color:#e6edf3;float:right;font-weight:600">{len(df):,} rows</span><br>
      <span style="color:#8b949e">Features</span>
      <span style="color:#e6edf3;float:right;font-weight:600">{df.shape[1]} cols</span><br>
      <span style="color:#8b949e">Sources</span>
      <span style="color:#e6edf3;float:right;font-weight:600">3 merged</span><br>
      <span style="color:#8b949e">AI Agents</span>
      <span style="color:#e6edf3;float:right;font-weight:600">3 agents</span>
    </div>""", unsafe_allow_html=True)
    st.markdown("<hr style='border-color:#21262d;margin:14px 0'>", unsafe_allow_html=True)
    st.caption("Built for SDG-12:\nResponsible Consumption\nand Production")


# ================================================================
# PAGE 1 — HOME DASHBOARD
# ================================================================
if "Home" in page:
    st.markdown('<div class="page-title">🌿 AI Sustainability Score for Products</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">SDG-12: Responsible Consumption and Production &nbsp;·&nbsp; {len(df):,} products analyzed</div>', unsafe_allow_html=True)
    st.markdown("<hr class='hdivider'>", unsafe_allow_html=True)

    avg = df["sustainability_score"].mean()
    hi  = (df["sustainability_label"]=="Highly Sustainable").sum()
    mo  = (df["sustainability_label"]=="Moderate").sum()
    un  = (df["sustainability_label"]=="Unsustainable").sum()

    c1,c2,c3,c4,c5 = st.columns(5)
    for col, lbl, val, cls, sub in [
        (c1,"Total Products",  f"{len(df):,}", "blue",   "All analyzed"),
        (c2,"Average Score",   f"{avg:.1f}",   "teal",   "Out of 100"),
        (c3,"Highly Sustain.", f"{hi:,}",      "green",  f"{hi/len(df)*100:.0f}% of total"),
        (c4,"Moderate",        f"{mo:,}",      "yellow", f"{mo/len(df)*100:.0f}% of total"),
        (c5,"Unsustainable",   f"{un:,}",      "red",    f"{un/len(df)*100:.0f}% of total"),
    ]:
        with col:
            st.markdown(f'<div class="kpi-card"><div class="kpi-lbl">{lbl}</div><div class="kpi-val {cls}">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns([3,2])
    with c1:
        st.markdown('<div class="sec-hdr">Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(df, x="sustainability_score", nbins=60, color_discrete_sequence=["#39d0d8"], template="plotly_dark")
        fig.add_vline(x=avg, line_dash="dash", line_color="#f85149", annotation_text=f"Mean {avg:.1f}", annotation_font_color="#f85149")
        fig.update_layout(**pc(), height=280, xaxis_title="Score (0–100)", yaxis_title="Products", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-hdr">Label Breakdown</div>', unsafe_allow_html=True)
        lc = df["sustainability_label"].value_counts()
        fig = px.pie(values=lc.values, names=lc.index, hole=0.6,
                     color_discrete_sequence=["#3fb950","#39d0d8","#d29922","#f85149"], template="plotly_dark")
        fig.update_layout(**pc(), height=280)
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-hdr">Avg Score by Category</div>', unsafe_allow_html=True)
        cat_s = df.groupby("category")["sustainability_score"].mean().sort_values()
        fig = px.bar(x=cat_s.values, y=cat_s.index, orientation='h', color=cat_s.values, color_continuous_scale="RdYlGn", template="plotly_dark")
        fig.update_layout(**pc(), height=340, showlegend=False, xaxis_title="Avg Score", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-hdr">Score by Transport Mode</div>', unsafe_allow_html=True)
        t_s = df.groupby("transport_mode")["sustainability_score"].mean().sort_values(ascending=False)
        fig = px.bar(x=t_s.index, y=t_s.values, color=t_s.values, color_continuous_scale="RdYlGn", template="plotly_dark")
        fig.update_layout(**pc(), height=340, showlegend=False, yaxis_title="Avg Score", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-hdr">Top Countries by Score</div>', unsafe_allow_html=True)
        cy = df.groupby("country_of_origin")["sustainability_score"].mean().nlargest(10).sort_values()
        fig = px.bar(x=cy.values, y=cy.index, orientation='h', color=cy.values, color_continuous_scale="Blues", template="plotly_dark")
        fig.update_layout(**pc(), height=320, showlegend=False, xaxis_title="Avg Score", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown('<div class="sec-hdr">Recyclability by Material</div>', unsafe_allow_html=True)
        mr = df.groupby("material_type")["recyclability_pct"].mean().sort_values(ascending=False).head(12)
        fig = px.bar(x=mr.index, y=mr.values, color=mr.values, color_continuous_scale="RdYlGn", template="plotly_dark")
        fig.update_layout(**pc(), height=320, showlegend=False, yaxis_title="Avg Recyclability %", xaxis_tickangle=-40, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)


# ================================================================
# PAGE 2 — PRODUCT ANALYZER
# ================================================================
elif "Product" in page:
    st.markdown('<div class="page-title">🔍 Product Sustainability Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Enter any product details to get an instant sustainability score, radar analysis, and AI insights</div>', unsafe_allow_html=True)
    st.markdown("<hr class='hdivider'>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1,1], gap="large")
    with col_l:
        st.markdown('<div class="sec-hdr">Product Details</div>', unsafe_allow_html=True)
        pname = st.text_input("Product Name", value="Plastic Water Bottle")
        c1, c2 = st.columns(2)
        with c1:
            material      = st.selectbox("Material Type",   sorted(MATERIAL_ECO.keys()))
            packaging     = st.selectbox("Packaging Type",  sorted(PACKAGING_ECO.keys()))
        with c2:
            certification = st.selectbox("Certification",   sorted(CERT_BONUS.keys()))
            transport     = st.selectbox("Transport Mode",  sorted(TRANSPORT_ECO.keys()))

        st.markdown('<div class="sec-hdr">Environmental Measurements</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            carbon   = st.number_input("Carbon Emission (kg CO2)", 0.0, 500.0,  45.0, 0.5)
            energy   = st.number_input("Energy Use (kWh)",          0.0, 2000.0,180.0, 1.0)
            water    = st.number_input("Water Use (liters)",         0.0, 1000.0, 95.0, 1.0)
        with c2:
            dist     = st.number_input("Transport Distance (km)",   0.0, 30000.0,8500.0,50.0)
            waste    = st.number_input("Waste Generated (kg)",       0.0, 200.0,  12.0, 0.5)
            lifespan = st.number_input("Product Lifespan (years)",   0.1, 50.0,   1.0,  0.5)
        recycle = st.slider("Recyclability (%)", 0, 100, 22)
        btn = st.button("Analyze Product", type="primary", use_container_width=True)

    with col_r:
        if btn:
            p = {"product_name":pname,"material_type":material,"packaging_type":packaging,
                 "certification":certification,"transport_mode":transport,
                 "carbon_emission_kg":carbon,"energy_use_kwh":energy,"water_use_liters":water,
                 "transport_dist_km":dist,"waste_generated_kg":waste,
                 "product_lifespan_yr":lifespan,"recyclability_pct":recycle}
            score, label_, m_s, k_s, c_b, t_s = compute_score(p)
            sc_col = score_color(score)

            st.markdown(f"""
            <div class="score-hero">
              <div style="font-size:0.75rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.1em">Sustainability Score</div>
              <div class="score-num" style="color:{sc_col}">{score}</div>
              <div style="font-size:0.75rem;color:#8b949e;margin-bottom:6px">out of 100</div>
              {score_badge(label_)}
            </div>""", unsafe_allow_html=True)

            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=score,
                number={"font":{"color":sc_col,"size":32}},
                gauge={"axis":{"range":[0,100],"tickcolor":"#484f58","tickfont":{"size":10}},
                       "bar":{"color":sc_col,"thickness":0.25},"bgcolor":"#0d1117","bordercolor":"#21262d",
                       "steps":[{"range":[0,35],"color":"#1f0a0c"},{"range":[35,55],"color":"#1f1608"},
                                {"range":[55,75],"color":"#0a1422"},{"range":[75,100],"color":"#0a1f12"}],
                       "threshold":{"line":{"color":"white","width":2},"value":score}}))
            fig.update_layout(**pc(), height=200)
            st.plotly_chart(fig, use_container_width=True)

            cn   = max(0,1-carbon/500)*100
            en_  = max(0,1-energy/2000)*100
            tn_  = max(0,1-dist/30000)*100
            wst_ = max(0,1-waste/200)*100
            ln_  = min(1,lifespan/50)*100
            cats   = ["Carbon","Recyclability","Material","Packaging","Energy","Transport","Lifespan","Waste"]
            values = [cn, recycle, m_s, k_s, en_, tn_, ln_, wst_]
            fig = go.Figure(go.Scatterpolar(
                r=values+[values[0]], theta=cats+[cats[0]], fill="toself",
                fillcolor="rgba(57,208,216,0.1)", line=dict(color=sc_col, width=2)))
            fig.update_layout(**pc(), height=280,
                polar=dict(bgcolor="#0d1117",
                    radialaxis=dict(visible=True,range=[0,100],gridcolor="#21262d",tickfont_size=9,color="#484f58"),
                    angularaxis=dict(color="#8b949e",tickfont_size=10)),
                showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown('<div class="sec-hdr">Score Breakdown</div>', unsafe_allow_html=True)
            for name, val in [("Carbon",cn),("Recyclability",float(recycle)),("Material",float(m_s)),
                               ("Packaging",float(k_s)),("Energy",en_),("Transport",tn_)]:
                col_ = "#3fb950" if val>=70 else "#d29922" if val>=40 else "#f85149"
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:10px;margin:4px 0">
                  <div style="width:90px;font-size:0.78rem;color:#8b949e">{name}</div>
                  <div style="flex:1;background:#21262d;border-radius:4px;height:8px">
                    <div style="width:{int(min(val,100))}%;background:{col_};border-radius:4px;height:8px"></div>
                  </div>
                  <div style="width:36px;text-align:right;font-size:0.78rem;color:{col_};font-weight:600">{val:.0f}</div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#161b22;border:1px dashed #30363d;border-radius:12px;padding:40px;text-align:center;margin-top:20px">
              <div style="font-size:2rem;margin-bottom:12px">🔬</div>
              <div style="color:#e6edf3;font-weight:600;margin-bottom:8px">Ready to Analyze</div>
              <div style="color:#8b949e;font-size:0.85rem">Fill in product details on the left<br>and click <b style="color:#e6edf3">Analyze Product</b></div>
              <div style="margin-top:20px;font-size:0.78rem;color:#484f58">
                75–100 Highly Sustainable &nbsp;|&nbsp; 55–74 Sustainable &nbsp;|&nbsp; 35–54 Moderate &nbsp;|&nbsp; 0–34 Unsustainable
              </div>
            </div>""", unsafe_allow_html=True)


# ================================================================
# PAGE 3 — EDA & INSIGHTS
# ================================================================
elif "EDA" in page:
    st.markdown('<div class="page-title">📊 EDA & Insights</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Exploratory analysis across {len(df):,} sustainability records</div>', unsafe_allow_html=True)
    st.markdown("<hr class='hdivider'>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["  Distributions  ","  Correlations  ","  Geographic  "])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="sec-hdr">Carbon Emission Distribution</div>', unsafe_allow_html=True)
            fig = px.histogram(df.sample(10000), x="carbon_emission_kg", nbins=50, color_discrete_sequence=["#f85149"], template="plotly_dark")
            fig.update_layout(**pc(), height=280, xaxis_title="Carbon (kg CO2)", yaxis_title="Count", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown('<div class="sec-hdr">Recyclability Distribution</div>', unsafe_allow_html=True)
            fig = px.histogram(df.sample(10000), x="recyclability_pct", nbins=50, color_discrete_sequence=["#3fb950"], template="plotly_dark")
            fig.update_layout(**pc(), height=280, xaxis_title="Recyclability %", yaxis_title="Count", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="sec-hdr">Score by Material Type</div>', unsafe_allow_html=True)
            ms = df.groupby("material_type")["sustainability_score"].mean().sort_values(ascending=False)
            fig = px.bar(x=ms.index, y=ms.values, color=ms.values, color_continuous_scale="RdYlGn", template="plotly_dark")
            fig.update_layout(**pc(), height=320, xaxis_tickangle=-45, yaxis_title="Avg Score", showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown('<div class="sec-hdr">Score by Certification</div>', unsafe_allow_html=True)
            cs = df.groupby("certification")["sustainability_score"].mean().sort_values(ascending=False)
            fig = px.bar(x=cs.index, y=cs.values, color=cs.values, color_continuous_scale="RdYlGn", template="plotly_dark")
            fig.update_layout(**pc(), height=320, xaxis_tickangle=-40, yaxis_title="Avg Score", showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown('<div class="sec-hdr">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
        corr_cols = ["carbon_emission_kg","energy_use_kwh","water_use_liters","recyclability_pct",
                     "product_lifespan_yr","waste_generated_kg","material_eco_score","packaging_eco_score","sustainability_score"]
        fig = px.imshow(df[corr_cols].corr(), color_continuous_scale="RdYlGn", text_auto=".2f", template="plotly_dark")
        fig.update_layout(**pc(), height=500)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('<div class="sec-hdr">Carbon vs Sustainability Score</div>', unsafe_allow_html=True)
        samp = df.sample(5000, random_state=42)
        fig = px.scatter(samp, x="carbon_emission_kg", y="sustainability_score", color="sustainability_label",
                         color_discrete_map={"Highly Sustainable":"#3fb950","Sustainable":"#39d0d8","Moderate":"#d29922","Unsustainable":"#f85149"},
                         opacity=0.45, template="plotly_dark")
        fig.update_layout(**pc(), height=360, xaxis_title="Carbon Emission (kg CO2)", yaxis_title="Sustainability Score")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown('<div class="sec-hdr">Avg Sustainability Score by Country of Origin</div>', unsafe_allow_html=True)
        cy = df.groupby("country_of_origin")["sustainability_score"].mean().reset_index()
        cy.columns = ["country","avg_score"]
        fig = px.choropleth(cy, locations="country", locationmode="country names", color="avg_score",
                            color_continuous_scale="RdYlGn", template="plotly_dark")
        fig.update_layout(**pc(), height=460, geo=dict(bgcolor="#0d1117",showframe=False,
                          showcoastlines=True,coastlinecolor="#21262d",landcolor="#161b22",showocean=True,oceancolor="#0d1117"))
        st.plotly_chart(fig, use_container_width=True)


# ================================================================
# PAGE 4 — AGENTIC AI SYSTEM
# ================================================================
elif "Agentic" in page:
    st.markdown('<div class="page-title">🤖 Agentic AI System</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">3 real AI agents analyze your product end-to-end — fully local, no API needed</div>', unsafe_allow_html=True)
    st.markdown("<hr class='hdivider'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="display:flex;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:20px">
      <div class="pipe-step">🔎 Agent 1 · Sustainability Analyst</div>
      <span style="color:#30363d;font-size:1.1rem;margin:0 2px">→</span>
      <div class="pipe-step">💡 Agent 2 · Eco Recommender</div>
      <span style="color:#30363d;font-size:1.1rem;margin:0 2px">→</span>
      <div class="pipe-step">📋 Agent 3 · Consumer Advisor</div>
    </div>""", unsafe_allow_html=True)

    with st.expander("Enter Product Details", expanded=True):
        c1,c2,c3 = st.columns(3)
        with c1:
            a_name  = st.text_input("Product Name",  "Plastic Water Bottle", key="an")
            a_mat   = st.selectbox("Material",  sorted(MATERIAL_ECO.keys()),  key="am")
            a_pkg   = st.selectbox("Packaging", sorted(PACKAGING_ECO.keys()), key="ap")
        with c2:
            a_cert  = st.selectbox("Certification",  sorted(CERT_BONUS.keys()),    key="ac")
            a_trans = st.selectbox("Transport Mode", sorted(TRANSPORT_ECO.keys()), key="at")
            a_carbon= st.number_input("Carbon (kg CO2)", 0.0, 500.0,   45.0, key="acarb")
        with c3:
            a_energy= st.number_input("Energy (kWh)",   0.0, 2000.0, 180.0, key="aen")
            a_water = st.number_input("Water (liters)", 0.0, 1000.0,  95.0, key="aw")
            a_dist  = st.number_input("Transport (km)", 0.0,30000.0,8500.0, key="ad")
        c1,c2,c3 = st.columns(3)
        with c1: a_waste = st.number_input("Waste (kg)",        0.0, 200.0,  12.0, key="awt")
        with c2: a_life  = st.number_input("Lifespan (years)",  0.1,  50.0,   1.0, key="al")
        with c3: a_units = st.number_input("Units Sold",        100, 100000, 5000, key="au")
        a_rec = st.slider("Recyclability (%)", 0, 100, 22, key="ar")
        run_btn = st.button("Run All 3 Agents", type="primary", use_container_width=True)

    if run_btn:
        p = {"product_name":a_name,"material_type":a_mat,"packaging_type":a_pkg,
             "certification":a_cert,"transport_mode":a_trans,
             "carbon_emission_kg":a_carbon,"energy_use_kwh":a_energy,
             "water_use_liters":a_water,"transport_dist_km":a_dist,
             "waste_generated_kg":a_waste,"product_lifespan_yr":a_life,
             "recyclability_pct":a_rec,"units_sold":a_units}
        score, label_, m_s, k_s, c_b, t_s = compute_score(p)
        p.update({"sustainability_score":score,"sustainability_label":label_,
                  "material_eco_score":m_s,"packaging_eco_score":k_s,
                  "certification_bonus":c_b,"transport_eco_score":t_s})
        with st.spinner("Running 3 agents..."):
            result = orchestrator.run(p)
        analysis = result["analysis"]; recs = result["recommendations"]; advice = result["advice"]
        proj = recs["projected_score"]; sc_col = score_color(score); pr_col = score_color(proj)

        c1,c2,c3,c4 = st.columns(4)
        risk = analysis["risk_level"]
        rc = {"LOW":"#3fb950","MEDIUM":"#d29922","HIGH":"#f85149","CRITICAL":"#f85149"}.get(risk,"#8b949e")
        for col, lbl, val, cls, sub in [
            (c1,"Current Score",  f"{score:.1f}", sc_col, label_),
            (c2,"Projected Score",f"{proj:.1f}",  pr_col, recs['projected_label']),
            (c3,"Possible Gain",  f"+{proj-score:.1f}", "#3fb950", f"{recs['total_recommendations']} recommendations"),
            (c4,"Risk Level",     risk, rc, f"{analysis['total_issues']} issues found"),
        ]:
            with col:
                st.markdown(f'<div class="kpi-card"><div class="kpi-lbl">{lbl}</div><div class="kpi-val" style="color:{cls}">{val}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Agent 1
        st.markdown('<div class="sec-hdr">🔎 Agent 1 — Sustainability Analyst</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Issues Found**")
            if analysis["issues"]:
                for iss in analysis["issues"]:
                    sev = iss["severity"]
                    cls = "issue-c" if sev=="CRITICAL" else "issue-h" if sev=="HIGH" else "issue-m"
                    col_ = "#f85149" if sev in ("CRITICAL","HIGH") else "#58a6ff"
                    st.markdown(f'<div class="{cls}"><div class="issue-title" style="color:{col_}">[{sev}] {iss["factor"]}</div><div class="issue-detail">{iss["detail"]}</div><div class="issue-pts" style="color:#484f58">Impact: {iss["impact_pts"]} pts</div></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="strength"><div class="issue-title" style="color:#3fb950">No critical issues found</div></div>', unsafe_allow_html=True)
            if analysis["warnings"]:
                st.markdown("**Warnings**")
                for w in analysis["warnings"]:
                    st.markdown(f'<div class="issue-m"><div class="issue-title" style="color:#58a6ff">{w["factor"]}</div><div class="issue-detail">{w["detail"]}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown("**Strengths**")
            if analysis["strengths"]:
                for s in analysis["strengths"]:
                    st.markdown(f'<div class="strength"><div class="issue-title" style="color:#3fb950">{s["factor"]}</div><div class="issue-detail">{s["detail"]}</div><div class="issue-pts" style="color:#3fb950">+{s["bonus_pts"]} pts</div></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="issue-h"><div class="issue-title" style="color:#d29922">No significant strengths</div></div>', unsafe_allow_html=True)

        # Agent 2
        st.markdown('<div class="sec-hdr">💡 Agent 2 — Eco Recommendation Agent</div>', unsafe_allow_html=True)
        if recs["recommendations"]:
            for rec in recs["recommendations"]:
                imp = rec["impact"]
                cls = "rec-high" if imp=="HIGH" else "rec-medium" if imp=="MEDIUM" else "rec-low"
                pill = "impact-pill-h" if imp=="HIGH" else "impact-pill-m" if imp=="MEDIUM" else "impact-pill-l"
                alts = " · ".join([f"{a['material']} (eco:{a['eco_score']})" for a in rec.get("alternatives",[])])
                st.markdown(f'''<div class="rec-card {cls}">
                  <div class="rec-title"><span class="{pill}">{imp}</span>&nbsp; {rec["category"]}: {rec["action"]}</div>
                  <div class="rec-why">{rec["why"]}</div>
                  <div class="rec-gain">Score improvement: +{rec["score_improvement"]} pts</div>
                  <div class="rec-sdg">{rec["sdg_impact"]}</div>
                  {f'<div style="color:#484f58;font-size:0.75rem;margin-top:3px">Alternatives: {alts}</div>' if alts else ''}
                </div>''', unsafe_allow_html=True)

            fig = go.Figure()
            fig.add_trace(go.Bar(x=["Current Score","Projected Score"], y=[score, proj],
                                  marker_color=[sc_col, pr_col],
                                  text=[f"{score:.1f}",f"{proj:.1f}"],
                                  textposition="outside", textfont=dict(color="#e6edf3",size=14), width=0.4))
            fig.update_layout(**pc(), height=240, yaxis_range=[0,115], showlegend=False, yaxis_title="Score")
            st.plotly_chart(fig, use_container_width=True)

        # Agent 3
        st.markdown('<div class="sec-hdr">📋 Agent 3 — Consumer Advisor</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            decision = advice["decision"]
            dec_cls = {"BUY":"dec-buy","CONSIDER":"dec-consider","CAUTION":"dec-caution","AVOID":"dec-avoid"}.get(decision,"dec-caution")
            dec_col = {"BUY":"#3fb950","CONSIDER":"#39d0d8","CAUTION":"#d29922","AVOID":"#f85149"}.get(decision,"#8b949e")
            dec_icon= {"BUY":"✅","CONSIDER":"🔵","CAUTION":"🟠","AVOID":"🔴"}.get(decision,"🔵")
            st.markdown(f'<div class="{dec_cls}"><div style="font-size:1.6rem">{dec_icon}</div><div class="dec-word" style="color:{dec_col}">{decision}</div><div class="dec-reason" style="color:{dec_col}">{advice["decision_reason"]}</div><div style="margin-top:10px;font-size:0.75rem;color:#484f58">Confidence: {advice["confidence"]}</div></div>', unsafe_allow_html=True)
        with c2:
            env = advice["environmental_impact"]
            st.markdown(f'''<div class="info-card">
              <div style="font-size:0.75rem;font-weight:600;color:#8b949e;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:10px">Environmental Impact</div>
              <div class="info-row"><span class="info-key">Annual CO2 (all units)</span><span class="info-val red">{env["annual_carbon_if_sold"]:,.0f} kg</span></div>
              <div class="info-row"><span class="info-key">Trees to offset</span><span class="info-val yellow">{env["trees_to_offset"]:,}</span></div>
              <div class="info-row"><span class="info-key">Water footprint</span><span class="info-val blue">{env["water_footprint"]:,.0f} L</span></div>
              <div class="info-row"><span class="info-key">Total waste</span><span class="info-val yellow">{env["waste_generated"]:,.0f} kg</span></div>
            </div>''', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="info-card"><div style="font-size:0.75rem;font-weight:600;color:#8b949e;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:10px">SDG Alignment</div>', unsafe_allow_html=True)
            for sdg in advice["sdg_alignment"]:
                cls = "sdg-ok" if sdg["status"]=="Aligned" else "sdg-no"
                st.markdown(f'<span class="{cls}">{sdg["goal"]}: {sdg["status"]}</span><br><div style="color:#484f58;font-size:0.75rem;margin:2px 0 8px 2px">{sdg["detail"]}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="summary-box"><div style="font-size:0.75rem;font-weight:600;color:#8b949e;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px">Agent Summary Report</div><div class="summary-text">{advice["summary"]}</div><div class="summary-ts">Analysis completed · {advice["advice_timestamp"]}</div></div>', unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="background:#161b22;border:1px dashed #30363d;border-radius:12px;padding:50px;text-align:center;margin-top:16px">
          <div style="font-size:2.5rem;margin-bottom:14px">🤖</div>
          <div style="color:#e6edf3;font-weight:600;font-size:1.1rem;margin-bottom:8px">3-Agent AI System Ready</div>
          <div style="color:#8b949e;font-size:0.85rem;line-height:1.6">
            Enter product details above and click <b style="color:#e6edf3">Run All 3 Agents</b><br>
            The pipeline analyzes environmental impact, generates recommendations, and gives a final verdict
          </div>
        </div>""", unsafe_allow_html=True)


# ================================================================
# PAGE 5 — DATASET EXPLORER
# ================================================================
elif "Dataset" in page:
    st.markdown('<div class="page-title">📋 Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Browse and filter all {len(df):,} sustainability records</div>', unsafe_allow_html=True)
    st.markdown("<hr class='hdivider'>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        f_source = st.multiselect("Filter by Source",
            df["source"].unique().tolist(), df["source"].unique().tolist())
    with c2:
        f_label = st.multiselect("Filter by Label",
            df["sustainability_label"].unique().tolist(), df["sustainability_label"].unique().tolist())
    with c3:
        s_min, s_max = st.slider("Score Range", 0, 100, (0, 100))
    with c4:
        top_n = st.selectbox("Show rows", [50, 100, 500, 1000], index=1)

    filtered = df[
        df["source"].isin(f_source) &
        df["sustainability_label"].isin(f_label) &
        (df["sustainability_score"] >= s_min) &
        (df["sustainability_score"] <= s_max)
    ]

    c1,c2,c3,c4 = st.columns(4)
    for col, lbl, val, cls in [
        (c1,"Matching Rows",      f"{len(filtered):,}",                              "blue"),
        (c2,"Avg Score",          f"{filtered['sustainability_score'].mean():.1f}",   "teal"),
        (c3,"Avg Carbon",         f"{filtered['carbon_emission_kg'].mean():.1f} kg",  "red"),
        (c4,"Avg Recyclability",  f"{filtered['recyclability_pct'].mean():.1f}%",     "green"),
    ]:
        with col:
            st.markdown(f'<div class="kpi-card"><div class="kpi-lbl">{lbl}</div><div class="kpi-val {cls}" style="font-size:1.5rem">{val}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<div style="color:#8b949e;font-size:0.82rem;margin-bottom:8px">Showing <b style="color:#e6edf3">{min(top_n,len(filtered)):,}</b> of <b style="color:#e6edf3">{len(filtered):,}</b> matching rows</div>', unsafe_allow_html=True)

    display_cols = ["product_id","source","product_name","category","material_type",
                    "packaging_type","certification","transport_mode",
                    "carbon_emission_kg","recyclability_pct","sustainability_score","sustainability_label"]
    st.dataframe(
        filtered[display_cols].head(top_n).style.background_gradient(subset=["sustainability_score"], cmap="RdYlGn"),
        use_container_width=True, height=420)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec-hdr">Filtered Statistics</div>', unsafe_allow_html=True)
        st.dataframe(filtered[["carbon_emission_kg","energy_use_kwh","recyclability_pct","sustainability_score"]].describe().round(2), use_container_width=True)
    with c2:
        st.markdown('<div class="sec-hdr">Label Distribution in Filter</div>', unsafe_allow_html=True)
        lc3 = filtered["sustainability_label"].value_counts().reset_index()
        lc3.columns = ["Label","Count"]
        fig = px.pie(lc3, values="Count", names="Label", hole=0.5,
                     color_discrete_sequence=["#3fb950","#39d0d8","#d29922","#f85149"], template="plotly_dark")
        fig.update_layout(**pc(), height=280)
        st.plotly_chart(fig, use_container_width=True)
