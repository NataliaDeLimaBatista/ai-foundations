"""Generate reproducible figures for AI Foundations, lesson 02.
Synthetic teaching data; no real agricultural or student observations.
Requires numpy, matplotlib, scikit-learn.
Run: python examples/regression_visuals.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

OUT = Path(__file__).resolve().parents[1] / "assets" / "regression"
OUT.mkdir(parents=True, exist_ok=True)
BG, PANEL, TEXT, MUTED, GRID = "#0A0D1A", "#111629", "#F1F4FF", "#A9B6D1", "#222C45"
PINK, CYAN, LIME, PURPLE = "#FF72B8", "#56E3EB", "#E1F7A8", "#9175FF"
CM = LinearSegmentedColormap.from_list("night_pixel", ["#202647", "#6950BB", "#EC65B3", "#5AE8E7", "#E1F7A8"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "axes.titlecolor": TEXT,
    "grid.color": GRID, "grid.alpha": .6,
    "figure.dpi": 120, "savefig.dpi": 180
})

def header(fig, number, title, subtitle):
    fig.text(.055,.945, f"AI FOUNDATIONS  /  02  /  {number}", color=PINK, fontsize=11, weight="bold", family="monospace")
    fig.text(.055,.887,title,fontsize=25,weight="bold")
    fig.text(.055,.837,subtitle,fontsize=12,color=MUTED)

def footer(fig, text):
    fig.text(.055,.037,text,fontsize=10,color=MUTED)

def score(y,p):
    return mean_absolute_error(y,p), np.sqrt(mean_squared_error(y,p))

def models():
    return [LinearRegression(), make_pipeline(StandardScaler(), SVR(kernel="rbf", C=100, epsilon=2, gamma=.6))]

def save(fig,name):
    fig.savefig(OUT/name,facecolor=BG)
    plt.close(fig)

# 01. A single predictor; response rises and falls around an optimum.
rng=np.random.default_rng(42)
x=rng.uniform(14,36,105)
y=78 - .47*(x-25)**2 + rng.normal(0,3.8,len(x))
Xtr,Xte,ytr,yte=train_test_split(x[:,None],y,test_size=.25,random_state=42)
xx=np.linspace(14,36,320)
fig=plt.figure(figsize=(13,7.3))
header(fig,"01","When a straight line is not enough","Synthetic plant-growth index  /  one predictor: temperature")
axes=fig.subplots(1,2)
fig.subplots_adjust(left=.085,right=.973,bottom=.18,top=.75,wspace=.18)
for ax,model,name,color in zip(axes,models(),["OLS  /  linear regression","SVR  /  RBF kernel"],[PINK,CYAN]):
    model.fit(Xtr,ytr)
    p=model.predict(xx[:,None]); pt=model.predict(Xte)
    mae,rmse=score(yte,pt)
    ax.scatter(Xtr[:,0],ytr,s=22,marker="s",c=MUTED,alpha=.52,edgecolors="none",label="Training points")
    ax.scatter(Xte[:,0],yte,s=38,marker="s",facecolors=BG,edgecolors=LIME,linewidths=1.1,label="Held-out points",zorder=4)
    for Xv,yv,pv in zip(Xte[:,0],yte,pt):
        ax.plot([Xv,Xv],[yv,pv],c=color,alpha=.26,lw=.9)
    if "SVR" in name:
        ax.fill_between(xx,p-2,p+2,color=color,alpha=.16,label="Epsilon tolerance ±2")
    ax.plot(xx,p,color=color,lw=3,zorder=3,label="Model prediction")
    ax.set(xlabel="Temperature (°C)",ylabel="Growth index" if ax is axes[0] else "",xlim=(14,36),ylim=(12,91))
    ax.set_title(name,loc="left",fontweight="bold",pad=13,fontsize=14)
    ax.grid(True,linestyle=":",lw=.7)
    ax.text(.035,.045,f"TEST MAE {mae:.1f}   |   RMSE {rmse:.1f}",transform=ax.transAxes,fontsize=11,family="monospace",color=color,weight="bold",
            bbox={"boxstyle":"round,pad=.5","facecolor":BG,"edgecolor":GRID})
legend_elements=[Line2D([0],[0],marker="s",color="none",markerfacecolor=MUTED,markersize=7,label="Training points"),
Line2D([0],[0],marker="s",color="none",markeredgecolor=LIME,markerfacecolor=BG,markersize=7,label="Held-out points"),
Line2D([0],[0],color=MUTED,alpha=.55,label="Vertical line = error")]
fig.legend(handles=legend_elements,loc="lower center",bbox_to_anchor=(.5,.075),ncol=3,frameon=False,fontsize=10)
footer(fig,"SYNTHETIC DATA  •  Same train/test split for both models  •  Epsilon band is not a confidence interval")
save(fig,"01-linear-vs-nonlinear.png")
print("2D scores", [(m.__class__.__name__, score(yte,m.fit(Xtr,ytr).predict(Xte))) for m in models()])

# 02. Two predictors, with a nonlinear interaction and a curved response surface.
rng=np.random.default_rng(43)
t=rng.uniform(14,36,200)
w=rng.uniform(15,85,200)
Y=82-.34*(t-24.5)**2-.027*(w-52)**2+.018*(t-24.5)*(w-52)+rng.normal(0,3.1,len(t))
X=np.c_[t,w]
Xtr,Xte,ytr,yte=train_test_split(X,Y,test_size=.25,random_state=42)
T,W=np.meshgrid(np.linspace(14,36,38),np.linspace(15,85,38))
mesh=np.c_[T.ravel(),W.ravel()]
fig=plt.figure(figsize=(13.6,8.0))
header(fig,"02","From a plane to a curved surface","Synthetic plant-growth index  /  two predictors: temperature + soil moisture")
norm=Normalize(vmin=15,vmax=88)
fig.subplots_adjust(left=.035,right=.915,bottom=.13,top=.76,wspace=.035)
for i,(model,title,color) in enumerate(zip(models(),["OLS  /  flat prediction plane","SVR  /  nonlinear prediction surface"],[PINK,CYAN]),1):
    ax=fig.add_subplot(1,2,i,projection="3d")
    model.fit(Xtr,ytr)
    zz=model.predict(mesh).reshape(T.shape)
    mae,rmse=score(yte,model.predict(Xte))
    ax.plot_surface(T,W,zz,facecolors=CM(norm(zz)),linewidth=0,antialiased=False,shade=False,alpha=.86,rstride=1,cstride=1)
    ax.plot_wireframe(T,W,zz,rstride=3,cstride=3,color="#D5EBFF",linewidth=.38,alpha=.34)
    ax.scatter(Xte[:,0],Xte[:,1],yte,s=20,marker="s",c=LIME,edgecolors=BG,linewidths=.4,alpha=.85,depthshade=False)
    ax.set_title(title,pad=14,loc="left",fontsize=14,fontweight="bold")
    ax.set_xlabel("Temperature (°C)",labelpad=9)
    ax.set_ylabel("Soil moisture (%)",labelpad=10)
    ax.set_zlabel("Growth index",labelpad=6)
    ax.set_zlim(5,92);ax.set_xlim(14,36);ax.set_ylim(15,85)
    ax.set_box_aspect((1,1,.75));ax.view_init(elev=27,azim=-128)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_pane_color((.055,.075,.135,1))
        axis._axinfo["grid"]["color"]=(.3,.36,.48,.4)
        axis._axinfo["grid"]["linewidth"]=.5
        axis.set_tick_params(labelsize=9)
    ax.text2D(.06,-.025,f"TEST MAE {mae:.1f}  |  RMSE {rmse:.1f}",transform=ax.transAxes,color=color,family="monospace",weight="bold")
sm=plt.cm.ScalarMappable(norm=norm,cmap=CM);sm.set_array([])
cax=fig.add_axes([.935,.25,.016,.43]);cb=fig.colorbar(sm,cax=cax);cb.set_label("Predicted growth index",color=MUTED,labelpad=10);cb.outline.set_edgecolor(GRID)
fig.text(.055,.071,"■  Held-out observations",color=LIME,fontsize=11)
footer(fig,"SYNTHETIC DATA  •  Shared input and vertical scales  •  The RBF model bends; OLS remains a plane.")
save(fig,"02-nonlinear-regression-3d.png")
print("3D scores", [(m.__class__.__name__, score(yte,m.fit(Xtr,ytr).predict(Xte))) for m in models()])

# 03. Equal MAE, unequal RMSE: transparent arithmetic.
errors=np.array([[2,2,2,2],[0,0,0,8]])
fig=plt.figure(figsize=(13,7.3))
header(fig,"03","Same MAE. Very different mistakes.","Four predictions  /  absolute errors in grade points")
gs=fig.add_gridspec(1,2,width_ratios=[1.55,1],left=.085,right=.965,top=.75,bottom=.18,wspace=.25)
ax=fig.add_subplot(gs[0,0])
for i,(ee,col,lab) in enumerate(zip(errors,[CYAN,PINK],["Model A · evenly spread","Model B · one large mistake"])):
    offset=(-.2 if i==0 else .2)
    bars=ax.bar(np.arange(4)+offset,ee,width=.35,color=col,label=lab,alpha=.95)
    for b,v in zip(bars,ee):
        ax.text(b.get_x()+b.get_width()/2,v+.15,str(v),ha="center",color=col,weight="bold")
ax.set_xticks(np.arange(4),["Case 1","Case 2","Case 3","Case 4"]); ax.set_ylim(0,9.5);ax.set_ylabel("Absolute error (points)")
ax.grid(axis="y",linestyle=":",lw=.7);ax.set_axisbelow(True)
ax.set_title("Individual errors",loc="left",pad=13,weight="bold",fontsize=14)
ax.legend(loc="upper left",frameon=False,labelcolor=TEXT,fontsize=10)
ax2=fig.add_subplot(gs[0,1])
maes=errors.mean(axis=1);rmses=np.sqrt((errors**2).mean(axis=1))
for i,(vals,col) in enumerate(zip([maes,rmses],[CYAN,PINK])):
    bars=ax2.bar(np.arange(2)+(-.2 if i==0 else .2),vals,width=.35,color=col,label=["MAE","RMSE"][i])
    for b,v in zip(bars,vals):ax2.text(b.get_x()+b.get_width()/2,v+.09,f"{v:.1f}",ha="center",color=col,weight="bold")
ax2.set_xticks(np.arange(2),["Model A","Model B"]);ax2.set_ylim(0,4.8);ax2.set_ylabel("Error (points)")
ax2.grid(axis="y",linestyle=":",lw=.7);ax2.set_axisbelow(True)
ax2.set_title("Evaluation metrics",loc="left",pad=13,weight="bold",fontsize=14)
ax2.legend(loc="upper left",frameon=False,labelcolor=TEXT,ncol=2)
fig.text(.085,.107,"MAE = mean(|error|)",color=CYAN,fontfamily="monospace",fontsize=11)
fig.text(.56,.107,"RMSE = sqrt(mean(error²))",color=PINK,fontfamily="monospace",fontsize=11)
footer(fig,"MAE measures the average absolute miss. RMSE gives larger misses more influence; neither is a model.")
save(fig,"03-mae-vs-rmse.png")
assert np.allclose(maes,[2,2]) and np.allclose(rmses,[2,4])
