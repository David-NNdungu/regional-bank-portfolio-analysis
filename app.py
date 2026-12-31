"""Historical regional-bank portfolio research; derived inputs from ECON 5220 report."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

TICKERS = ["WBS","CFR","BPOP","CBSH","ONB","PNFP","OZK","FLG","WTFC","HWC"]
NAMES = ["Webster Financial","Cullen/Frost Bankers","Popular","Commerce Bancshares","Old National Bancorp","Pinnacle Financial Partners","Bank OZK","Flagstar Financial","Wintrust Financial","Hancock Whitney"]
SCORE = np.array([.460,-1.018,-.218,-1.295,-.126,-.141,.075,2.443,-.104,-.075])
BP = [.9350,.4229,.8474,.3952,.8825,.7029,1.0622,1.9797,.7153,.8759]
CFP = [.0858,.0075,.0300,-.0164,.0344,.0571,.0302,.2019,.0592,.0404]
MU = .045623 + .009494*SCORE
BASE = np.array([.128029,.053524,.15,.15,.15,0,.118447,.10,.15,0])
EQUAL = np.repeat(.1,10)
COV = np.array([
[.03748,.02427,.02304,.01576,.01822,.03637,.02742,.02580,.02480,.03210],
[.02427,.02716,.01843,.01327,.01487,.02917,.02332,.02113,.02066,.02613],
[.02304,.01843,.02553,.01213,.01412,.02956,.02196,.02112,.01953,.02671],
[.01576,.01327,.01213,.01178,.00997,.01888,.01454,.01320,.01333,.01702],
[.01822,.01487,.01412,.00997,.01529,.02269,.01657,.01558,.01516,.01995],
[.03637,.02917,.02956,.01888,.02269,.05830,.03332,.03320,.03016,.04047],
[.02742,.02332,.02196,.01454,.01657,.03332,.03491,.02639,.02325,.03011],
[.02580,.02113,.02112,.01320,.01558,.03320,.02639,.04617,.02099,.02971],
[.02480,.02066,.01953,.01333,.01516,.03016,.02325,.02099,.02672,.02688],
[.03210,.02613,.02671,.01702,.01995,.04047,.03011,.02971,.02688,.04694]])
FACTORS = pd.DataFrame({"Factor":["NPM","OPM","ROA","MOM","CF/P","ROE","B/P","OI/P","Value composite"],"Mean rank IC":[-.209,-.201,-.178,-.094,.116,-.073,.057,-.038,.103],"IC p-value":[.005,.006,.037,.114,.176,.429,.471,.649,.226],"FM t-stat":[-.52,-.38,-1.77,-1.60,.35,-1.74,.62,.15,np.nan]})
BLUE="#245B8D"; TEAL="#137E79"; AMBER="#B76A24"
def stats(w, a=3):
    v=float(w@COV@w); r=float(w@MU)
    return r, np.sqrt(v), r-a*v/2
def solve(a=3, cap=.15, flg=.10):
    limits=np.full(10,cap); limits[7]=min(cap,flg)
    if limits.sum()<1-1e-9: raise ValueError("Infeasible limits")
    res=minimize(lambda w: -(w@MU-a*(w@COV@w)/2),limits/limits.sum(),jac=lambda w: -(MU-a*COV@w),bounds=[(0,x) for x in limits],constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones(10)}],method="SLSQP",options={"ftol":1e-13,"maxiter":1000})
    if not res.success: raise RuntimeError(res.message)
    return res.x
def risk_contribution(w):
    return w*(COV@w)/(w@COV@w)
def chart(fig, height=385):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=10,r=10,t=25,b=25),font=dict(color="#25384b",size=13),legend=dict(orientation="h",y=1.08),paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,width="stretch")
def render():
    st.set_page_config(page_title="Regional bank portfolio | David Ndungu",layout="wide")
    st.markdown("""<style>.block-container{max-width:1250px;padding-top:3rem;}[data-testid="stMetric"]{border:1px solid #dce4eb;border-radius:8px;padding:14px 16px;}[data-testid="stMetricValue"]{font-size:1.65rem;}</style>""",unsafe_allow_html=True)
    st.caption("QUANTITATIVE EQUITY RESEARCH  /  DAVID NJIHIA NDUNGU")
    st.title("Regional bank portfolio construction")
    st.caption("Equity factor research • Information date: March 1, 2025 • Quarterly horizon")
    st.markdown("This research evaluates whether equity valuation signals and covariance-based portfolio optimization can improve risk-adjusted allocation across ten U.S. regional banks. Using 200 bank-quarter observations, the analysis tests eight factor signals, estimates expected returns using Fama–MacBeth regressions, and applies Ledoit–Wolf covariance shrinkage to construct a constrained mean–variance portfolio.")
    st.caption("Objective: reduce portfolio volatility while preserving estimated returns. Model estimates are not realized investment performance.")
    cols=st.columns(4)
    cols[0].metric("Optimized quarterly volatility","13.87%","−1.46 pp vs equal weight",delta_color="inverse")
    cols[1].metric("Relative risk reduction","9.54%")
    cols[2].metric("Fitted quarterly return","4.56%","Essentially unchanged",delta_color="off")
    cols[3].metric("Optimized holdings","8 / 10")
    st.caption("Reported original allocation, using 200 bank-quarter observations (2020–2024), 19 quarterly price returns per bank, and 72.92% Ledoit–Wolf shrinkage.")
    a=st.sidebar.slider("Risk aversion",0.0,12.0,3.0,.5)
    cap=st.sidebar.slider("Maximum bank weight (%)",12,30,15)/100
    flg=st.sidebar.slider("Flagstar cap (%)",0,25,10)/100
    w=solve(a,cap,flg)
    sr,sv,su=stats(w,a); er,ev,eu=stats(EQUAL,a)
    overview,factors,risk,scenario,method=st.tabs(["Allocation","Factor research","Risk analytics","Scenario lab","Methodology"])
    with overview:
        st.subheader("Original optimized allocation")
        df=pd.DataFrame({"Ticker":TICKERS,"Equal weight (%)":EQUAL*100,"Optimized (%)":BASE*100})
        fig=go.Figure([go.Bar(x=df.Ticker,y=df["Equal weight (%)"],name="Equal weight",marker_color="#BAC8D6"),go.Bar(x=df.Ticker,y=df["Optimized (%)"],name="Original optimized",marker_color=BLUE)])
        fig.update_layout(barmode="group",yaxis_title="Weight (%)")
        chart(fig)
        st.dataframe(pd.DataFrame({"Ticker":TICKERS,"Company":NAMES,"Value score":SCORE,"Fitted return (%)":MU*100,"Quarterly volatility (%)":np.sqrt(np.diag(COV))*100,"Original weight (%)":BASE*100}).round(3),hide_index=True,width="stretch")
        st.markdown("**Investment rationale:** Commerce Bancshares reaches its 15% cap despite the lowest fitted return, reflecting its lower volatility. Flagstar's high value score is tempered by a 10% cap; Pinnacle and Hancock Whitney receive zero weights.")
    with factors:
        st.subheader("Eight candidate factors and composite")
        fig=px.bar(FACTORS.sort_values("Mean rank IC"),x="Mean rank IC",y="Factor",orientation="h",color="Mean rank IC",color_continuous_scale=["#B76A24","#D8E3EB","#137E79"],color_continuous_midpoint=0)
        chart(fig)
        st.dataframe(FACTORS,hide_index=True,width="stretch")
        st.warning("Composite mean rank IC = 0.103 (p = 0.226). The positive value signal is statistically weak; it should not be treated as evidence of reliable out-of-sample alpha.")
        st.subheader("Value ranking")
        ranked=pd.DataFrame({"Ticker":TICKERS,"Book / price":BP,"Cash flow / price":CFP,"Composite z-score":SCORE,"Fitted return (%)":MU*100}).sort_values("Composite z-score",ascending=False)
        chart(px.bar(ranked,x="Ticker",y="Composite z-score",color_discrete_sequence=[TEAL]))
        st.dataframe(ranked.round(4),hide_index=True,width="stretch")
        st.latex(r"\hat r_i=0.045623+0.009494 V_i")
    with risk:
        st.subheader("Shrinkage correlation and concentration")
        s=np.sqrt(np.diag(COV)); corr=COV/np.outer(s,s)
        fig=px.imshow(corr,x=TICKERS,y=TICKERS,zmin=0,zmax=1,text_auto=".2f",color_continuous_scale="Blues",aspect="auto")
        chart(fig,470)
        rc=pd.DataFrame({"Ticker":TICKERS,"Weight (%)":BASE*100,"Variance contribution (%)":risk_contribution(BASE)*100})
        chart(px.bar(rc,x="Ticker",y=["Weight (%)","Variance contribution (%)"],barmode="group",color_discrete_sequence=[BLUE,TEAL]))
        st.caption("Contribution to portfolio variance: wᵢ(Σw)ᵢ / (w′Σw). The historical covariance estimates are rounded to five decimals.")
        st.markdown("**Flagstar sensitivity:** historical quarterly volatility fell from 21.49% to 14.74% when its 2024Q1 price collapse was excluded. Its average correlation with peers rose from 0.326 to 0.422. This motivates the conservative cap.")
    with scenario:
        st.subheader("Re-optimize the portfolio")
        st.caption("Adjust the sidebar controls. This independent Python implementation uses the rounded report covariance and scores; default weights may differ slightly from the original Excel Solver result.")
        c=st.columns(4)
        c[0].metric("Fitted quarterly return",f"{sr:.2%}")
        c[1].metric("Quarterly volatility",f"{sv:.2%}",f"{(sv-ev)*100:+.2f} pp vs equal",delta_color="inverse")
        c[2].metric("Mean–variance utility",f"{su:.4f}")
        c[3].metric("Holdings",str(int((w>1e-6).sum())))
        sim=pd.DataFrame({"Ticker":TICKERS,"Original (%)":BASE*100,"Scenario (%)":w*100,"Risk contribution (%)":risk_contribution(w)*100})
        chart(px.bar(sim,x="Ticker",y=["Original (%)","Scenario (%)"],barmode="group",color_discrete_sequence=["#BAC8D6",BLUE]))
        st.dataframe(sim.round(3),hide_index=True,width="stretch")
        st.success(f"Control checks: weights {w.sum():.2%}; long-only; largest exposure {w.max():.2%}; Flagstar {w[7]:.2%}.")
        st.download_button("Download scenario weights",sim.to_csv(index=False),"portfolio_scenario.csv","text/csv")
    with method:
        st.subheader("Model design and evidence")
        st.markdown("**Data:** 10 regional banks × 20 quarters; 350 missing source cells reconciled from supplied supplemental and cleaned data; no imputation. Financial signals lagged to approximate reporting availability. Price-only returns exclude dividends.")
        st.markdown("**Factor tests:** cross-sectional Spearman rank information coefficients, top-minus-bottom spreads and Fama–MacBeth regressions. Book-to-price and cash-flow-to-price are equally weighted after clipping input z-scores to ±2, then re-standardized.")
        st.latex(r"\Sigma_{LW}=0.7292 F+(1-0.7292)S")
        st.latex(r"\max_w\ w^\top\hat\mu-\frac{A}{2}w^\top\Sigma_{LW}w")
        st.markdown("**Constraints:** fully invested, long-only, unleveraged; original 15% single-name cap and 10% Flagstar cap. Benchmark is 10% in each bank. Original optimization used Excel Solver; this dashboard uses SciPy SLSQP for interactive scenarios.")
        st.markdown("**Limitations:** small sample; in-sample factor selection; no realized out-of-sample performance, dividends or trading costs. No raw Bloomberg data distributed. Source: December 2026 quantitative portfolio research report, Tables 2–6 and Appendix D.")
if __name__=="__main__":
    render()
