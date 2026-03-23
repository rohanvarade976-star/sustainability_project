# AI Sustainability Score for Products
## SDG-12: Responsible Consumption and Production

### Quick Setup

```powershell
# 1. Create virtual environment
python -m venv venv --without-pip

# 2. Activate
venv\Scripts\activate

# 3. Install pip
python -m ensurepip
python -m pip install --upgrade pip

# 4. Install libraries
pip install -r requirements.txt

# 5. Run dashboard
streamlit run app.py
```

### Project Structure
```
sustainability_project/
├── app.py                             ← Main dashboard (5 pages)
├── requirements.txt
├── README.md
├── data/
│   └── sustainability_master_dataset.csv  ← 2,30,000 rows
├── agents/
│   ├── __init__.py
│   └── sustainability_agents.py       ← 3 real AI agents
└── utils/
    ├── __init__.py
    ├── data_loader.py
    └── score_engine.py
```

### Pages
1. Home Dashboard — KPIs, charts, score distribution
2. Product Analyzer — Enter any product, get instant score + radar + bar chart
3. EDA & Insights — Distributions, correlations heatmap, world map
4. Agentic AI System — 3 real agents: Analyst, Recommender, Advisor
5. Dataset Explorer — Browse/filter all 2,30,000 records

### Fixes Applied
- All SVG icon code removed from Streamlit labels/multiselects/sliders
- No raw HTML rendered as text anywhere
- Cleaner dark UI with proper color coding
- All 5 pages fully functional
