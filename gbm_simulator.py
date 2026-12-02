"""Stock Price Scenario Simulator (geometric Brownian motion).
Run: python gbm_simulator.py   -> writes charts, results.json and a PDF report.
Needs: numpy, matplotlib, reportlab."""
import json, math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

# ---- Settings (change these) ----
S0, MU, SIGMA, T, PATHS, SEED = 100.0, 0.09, 0.25, 1.0, 3000, 42
OUT = "."          # folder for outputs
# ---------------------------------
steps = min(260, max(20, round(T*252))); dt = T/steps
rng = np.random.default_rng(SEED)
Z = rng.standard_normal((PATHS//2, steps)); Z = np.vstack([Z, -Z])      # antithetic sampling
logp = np.cumsum((MU-.5*SIGMA**2)*dt + SIGMA*math.sqrt(dt)*Z, axis=1)
X = np.hstack([np.full((len(Z),1), S0), S0*np.exp(logp)])               # exact GBM solution
fin = X[:,-1]; n = len(fin)
Phi = lambda x: .5*(1+math.erf(x/math.sqrt(2)))
m1 = (MU-.5*SIGMA**2)*T; s1 = SIGMA*math.sqrt(T)
theory = {"Mean final price":(fin.mean(), S0*math.exp(MU*T)),
 "Median final price":(np.median(fin), S0*math.exp(m1)),
 "5th percentile":(np.percentile(fin,5), S0*math.exp(m1-1.6449*s1)),
 "95th percentile":(np.percentile(fin,95), S0*math.exp(m1+1.6449*s1)),
 "Chance of ending below start":((fin<S0).mean()*100, 100*Phi(-m1/s1))}
err = 100*(fin.mean()-S0*math.exp(MU*T))/(S0*math.exp(MU*T))
se = 100*fin.std(ddof=1)/math.sqrt(n)/(S0*math.exp(MU*T))
json.dump({"S0":S0,"mu":MU,"sigma":SIGMA,"T":T,"paths":n,"err":err,"se":se,
           "rows":{k:list(v) for k,v in theory.items()}}, open(f"{OUT}/results.json","w"))

acc, neg = "#0e7c86", "#b3412e"
t = np.linspace(0, T, steps+1); q = np.percentile(X, [5,25,50,75,95], axis=0)
fig, ax = plt.subplots(figsize=(7,3.6))
for p in X[:40]: ax.plot(t, p, color="#12303b", alpha=.12, lw=.7)
ax.fill_between(t,q[0],q[4],color=acc,alpha=.18); ax.fill_between(t,q[1],q[3],color=acc,alpha=.3)
ax.plot(t,q[2],color=acc,lw=2.2); ax.axhline(S0,color="gray",ls="--",lw=1)
ax.set_xlabel("Years"); ax.set_title(f"{n:,} simulated paths: median with 25-75% and 5-95% bands",fontsize=10)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fan.png",dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(7,3))
lo, hi = np.percentile(fin,[.5,99.5]); ax.hist(fin,bins=40,range=(lo,hi),density=True,color=acc,alpha=.55)
xs = np.linspace(lo,hi,200); ax.plot(xs, np.exp(-(np.log(xs/S0)-m1)**2/(2*s1**2))/(xs*s1*math.sqrt(2*math.pi)), color=neg, lw=2)
ax.axvline(S0,color="gray",ls="--",lw=1); ax.set_yticks([]); ax.set_title("Final price: simulation (bars) versus exact lognormal (line)",fontsize=10)
for s in ("top","right","left"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/hist.png",dpi=200); plt.close()

ss = getSampleStyleSheet(); INK = colors.HexColor("#12303b")
H = ParagraphStyle("H",parent=ss["Title"],fontName="Times-Bold",textColor=INK,alignment=0,fontSize=24)
H2 = ParagraphStyle("H2",parent=ss["Heading2"],fontName="Times-Bold",textColor=INK)
B = ParagraphStyle("B",parent=ss["Normal"],fontSize=10,leading=14,textColor=INK)
def tb(d,cw):
    t_=Table(d,colWidths=cw); t_.setStyle(TableStyle([("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#cfdce3")),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e3eef2")),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("ALIGN",(1,0),(-1,-1),"RIGHT"),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)])); return t_
f = lambda k,v: f"{v:.1f}%" if "Chance" in k else f"{v:.2f}"
rows = [["Measure","Simulated","Theory"]]+[[k,f(k,a),f(k,b)] for k,(a,b) in theory.items()]
S = [Paragraph("Stock price scenario report",H),
 Paragraph(f"Geometric Brownian motion, dS = &mu;S dt + &sigma;S dW. Start price {S0:g}, drift {MU*100:.1f}% per year, volatility {SIGMA*100:.0f}% per year, horizon {T:g} year, {n:,} paths.",B),Spacer(1,8),
 Image(f"{OUT}/fan.png",width=16.4*cm,height=16.4*cm*3.6/7),Image(f"{OUT}/hist.png",width=16.4*cm,height=16.4*cm*3/7),
 Paragraph("Simulation versus theory",H2),tb(rows,[8*cm,4*cm,4*cm]),Spacer(1,6),
 Paragraph(f"Calibration error of the mean: {err:+.2f}% (standard error &plusmn;{se:.2f}%). More paths shrink the error. Inputs are illustrative, not market data.",B)]
SimpleDocTemplate(f"{OUT}/Stock_Scenario_Report.pdf",pagesize=A4,leftMargin=1.8*cm,rightMargin=1.8*cm,topMargin=1.5*cm,bottomMargin=1.5*cm,title="Stock price scenario report").build(S)
print(json.dumps({k:[round(a,2),round(b,2)] for k,(a,b) in theory.items()}), round(err,2), round(se,2))
