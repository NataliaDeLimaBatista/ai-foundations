"""Reproducible, synthetic teaching figures for AI Foundations lessons 03 and 04.
Requires NumPy and Matplotlib. Run from repo root:
    python examples/math_ethics_visuals.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
BG,PANEL,TEXT,MUTED,GRID="#0A0D1A","#111629","#F1F4FF","#A9B6D1","#27314D"
PINK,CYAN,LIME,PURPLE="#FF72B8","#56E3EB","#E1F7A8","#9175FF"
CM=LinearSegmentedColormap.from_list("night",["#23284D","#6853BA","#EC65B3","#56E3EB","#E1F7A8"])
plt.rcParams.update({"figure.facecolor":BG,"axes.facecolor":PANEL,"font.family":"DejaVu Sans",
 "font.size":11,"axes.labelcolor":MUTED,"axes.edgecolor":GRID,"axes.titlecolor":TEXT,
 "xtick.color":MUTED,"ytick.color":MUTED,"text.color":TEXT,"grid.color":GRID,"savefig.dpi":180})
def heading(fig, tag, title, sub):
    fig.text(.055,.945,"AI FOUNDATIONS  /  "+tag,color=PINK,weight="bold",family="monospace",fontsize=11)
    fig.text(.055,.887,title,fontsize=25,weight="bold")
    fig.text(.055,.837,sub,fontsize=12,color=MUTED)
def foot(fig,s): fig.text(.055,.037,s,fontsize=10,color=MUTED)
def save(fig,folder,name):
    p=ROOT/"assets"/folder/name;p.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(p,facecolor=BG);plt.close(fig)

# MATHEMATICS 01: dot product, magnitude and cosine.
q=np.array([2,1]); keys=np.array([[4,2],[-1,2],[-2,-1]])
dot=keys@q
cos=dot/(np.linalg.norm(q)*np.linalg.norm(keys,axis=1))
assert np.allclose(dot,[10,0,-5]) and np.allclose(cos,[1,0,-1])
fig=plt.figure(figsize=(13,7.3))
heading(fig,"03  /  01","How similar are two vectors?","A query q = (2, 1) compared with three keys  /  dot product and cosine similarity")
grid=fig.add_gridspec(1,2,width_ratios=[1,1.3],left=.075,right=.965,top=.75,bottom=.18,wspace=.27)
ax=fig.add_subplot(grid[0,0]);ax.set_aspect("equal")
ax.set(xlim=(-3,5),ylim=(-2.7,3.8),xlabel="Dimension 1",ylabel="Dimension 2")
ax.axhline(0,color=MUTED,lw=.8,alpha=.55);ax.axvline(0,color=MUTED,lw=.8,alpha=.55);ax.grid(True,linestyle=":",alpha=.55);ax.set_axisbelow(True)
for v,col,lab in zip(keys,[CYAN,LIME,PURPLE],["k₁=(4, 2)","k₂=(-1, 2)","k₃=(-2, -1)"]):
    ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=col,lw=3,mutation_scale=17))
ax.annotate("",xy=q,xytext=(0,0),arrowprops=dict(arrowstyle="-|>",color=PINK,lw=3.7,mutation_scale=19))
for x,y,t,c in [(4.1,2.2,"k₁",CYAN),(-1.35,2.13,"k₂",LIME),(-2.2,-1.45,"k₃",PURPLE),(2.05,.63,"q",PINK)]:
    ax.text(x,y,t,color=c,weight="bold",fontsize=14)
ax.set_title("Vectors as geometric arrows",loc="left",pad=12,weight="bold")
ax2=fig.add_subplot(grid[0,1]);ax2.set_axis_off()
ax2.text(0,.96,"The arithmetic",transform=ax2.transAxes,weight="bold",fontsize=15)
ax2.text(0,.865,"q · k = q₁k₁ + q₂k₂",transform=ax2.transAxes,color=CYAN,fontfamily="monospace",fontsize=13)
ax2.text(0,.79,"cos θ = (q · k) / (‖q‖ ‖k‖)",transform=ax2.transAxes,color=PINK,fontfamily="monospace",fontsize=13)
xs=[.035,.365,.735];rows=[("KEY","DOT PRODUCT","COSINE"),("k₁  (4, 2)","10","+1"),("k₂  (-1, 2)","0","0"),("k₃  (-2, -1)","-5","−1")]
for i,row in enumerate(rows):
    y=.68-i*.138
    ax2.add_patch(Rectangle((0,y-.045),.98,.12,transform=ax2.transAxes,facecolor=PANEL if i%2 else "#171F34",edgecolor=GRID,linewidth=.7))
    color=[MUTED,CYAN,LIME,PURPLE][i]
    for j,t in enumerate(row):ax2.text(xs[j],y+.012,t,transform=ax2.transAxes,color=color,fontsize=11,weight="bold" if i else "normal")
ax2.text(0,.12,"A larger vector can have a larger dot product\nwithout pointing in a more similar direction.",transform=ax2.transAxes,color=MUTED,fontsize=12,linespacing=1.5)
foot(fig,"DOT PRODUCT measures alignment and magnitude  •  COSINE measures direction only, for nonzero vectors.")
save(fig,"mathematics","01-vectors-and-similarity.png")

# MATHEMATICS 02: gradient descent on a two-parameter squared loss.
x=np.array([-2.,-1.,0.,1.,2.]);y=np.array([-3.0,-1.15,.55,2.05,3.75])
X=np.c_[x,np.ones_like(x)]
def loss(w):return np.mean((X@w-y)**2)
def grad(w):return 2*X.T@(X@w-y)/len(y)
w=np.array([-1.9,-1.8]); path=[w.copy()]
for _ in range(13):
    w=w-.13*grad(w);path.append(w.copy())
path=np.array(path); costs=np.array([loss(w) for w in path]); wstar=np.linalg.lstsq(X,y,rcond=None)[0]
assert np.all(np.diff(costs)<=1e-10)
a,b=np.meshgrid(np.linspace(-2.2,2.8,65),np.linspace(-2.4,2.4,65))
z=np.mean((a[...,None]*x+b[...,None]-y)**2,axis=-1)
fig=plt.figure(figsize=(13.6,8))
heading(fig,"03  /  02","Learning is a walk downhill","Squared error landscape for the line ŷ = a x + b  /  gradient descent with fixed step size")
gs=fig.add_gridspec(1,2,left=.07,right=.94,bottom=.19,top=.75,wspace=.22)
ax=fig.add_subplot(gs[0,0]);cn=ax.contourf(a,b,z,levels=21,cmap=CM,alpha=.95)
ax.contour(a,b,z,levels=10,colors="#B2C4E4",linewidths=.5,alpha=.42)
ax.plot(*path.T,color=TEXT,lw=2.1,marker="s",ms=5,markerfacecolor=PINK,markeredgecolor=BG,zorder=3)
ax.scatter(*wstar,s=115,marker="*",color=LIME,edgecolors=BG,zorder=4)
ax.text(path[0,0]+.10,path[0,1]+.17,"start",color=TEXT,weight="bold");ax.text(wstar[0]+.16,wstar[1]+.15,"minimum",color=TEXT,weight="bold")
ax.set(xlabel="Slope a",ylabel="Intercept b")
ax.set_title("Top view · loss contours",loc="left",weight="bold",pad=12)
ax3=fig.add_subplot(gs[0,1],projection="3d")
ax3.plot_surface(a,b,z,cmap=CM,rstride=2,cstride=2,linewidth=.2,edgecolor="#8492BC",alpha=.85,antialiased=False)
ax3.plot(path[:,0],path[:,1],costs,color=TEXT,lw=2.6,marker="s",ms=4,markerfacecolor=PINK,zorder=5)
ax3.scatter(wstar[0],wstar[1],loss(wstar),color=LIME,marker="*",s=92,depthshade=False)
ax3.set_xlabel("Slope a");ax3.set_ylabel("Intercept b");ax3.set_zlabel("Mean squared error")
ax3.view_init(elev=27,azim=-128);ax3.set_box_aspect((1,1,.75))
for axis in [ax3.xaxis,ax3.yaxis,ax3.zaxis]:
    axis.set_pane_color((.055,.075,.135,1));axis._axinfo["grid"]["color"]=(.3,.36,.48,.4)
ax3.set_title("3D view · one loss surface",fontsize=14,loc="left",weight="bold",pad=12)
fig.text(.075,.095,f"INITIAL LOSS {costs[0]:.2f}  →  FINAL LOSS {costs[-1]:.3f}",family="monospace",color=CYAN,weight="bold",fontsize=12)
foot(fig,"ILLUSTRATIVE LINEAR REGRESSION  •  Each pink square is an update opposite to the gradient  •  Green star: exact least-squares minimum.")
save(fig,"mathematics","02-gradient-descent.png")

# ETHICS 01: fixed synthetic examples, group sizes 90 and 10; each square is one person.
actual_errors=np.array([[1]*90+[9]*10,[2]*90+[3]*10])
groupmae=np.c_[actual_errors[:,:90].mean(1),actual_errors[:,90:].mean(1)]
overall=actual_errors.mean(1)
assert np.allclose(overall,[1.8,2.1])
fig=plt.figure(figsize=(13.5,7.8))
heading(fig,"04  /  01","A better average can hide worse errors","100 fictional students  /  same group membership and outcomes  /  illustrative absolute errors")
gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.13],left=.065,right=.97,top=.72,bottom=.20,wspace=.25)
cmap=LinearSegmentedColormap.from_list("errors",["#24304B",CYAN,PURPLE,PINK])
norm=Normalize(0,9)
for i,(label,col) in enumerate(zip(["Model A","Model B"],[PINK,CYAN])):
    ax=fig.add_subplot(gs[0,i]); data=actual_errors[i].reshape(10,10)
    ax.imshow(data,cmap=cmap,norm=norm,interpolation="nearest")
    ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,10,1),minor=True)
    ax.grid(which="minor",color=BG,linewidth=1.8);ax.tick_params(which="both",bottom=False,left=False,labelleft=False,labelbottom=False)
    ax.add_patch(Rectangle((-.5,8.5),10,1,fill=False,edgecolor=LIME,linewidth=2.5))
    ax.set_title(label,loc="left",pad=9,weight="bold",fontsize=15)
    ax.text(.5,-.105,f"Overall MAE {overall[i]:.1f}",transform=ax.transAxes,ha="center",color=col,weight="bold",family="monospace",fontsize=12)
ax=fig.add_subplot(gs[0,2])
for j,(vals,col,lab) in enumerate(zip(groupmae.T,[CYAN,PINK],["Group 1 · 90 students","Group 2 · 10 students"])):
    bars=ax.bar(np.arange(2)+(-.2 if j==0 else .2),vals,width=.36,color=col,label=lab)
    for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v+.20,f"{v:.0f}",ha="center",color=col,weight="bold")
ax.set_xticks([0,1],["Model A","Model B"]);ax.set_ylim(0,10.6);ax.set_ylabel("Group MAE (grade points)");ax.set_title("What the average hides",loc="left",weight="bold",pad=12)
ax.grid(axis="y",linestyle=":",alpha=.6);ax.set_axisbelow(True)
ax.legend(loc="upper left",frameon=False,fontsize=9)
cax=fig.add_axes([.09,.125,.48,.017]);cb=fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,norm=norm),cax=cax,orientation="horizontal");cb.set_ticks([0,3,6,9]);cb.set_label("Absolute error (points)")
fig.text(.65,.117,"Green outline = Group 2\nEach square = one fictional student.",color=LIME,fontsize=10)
foot(fig,"SYNTHETIC SCENARIO  •  The smallest group has 10% of the weight in the overall MAE.  •  Lower MAE alone does not establish fairness.")
save(fig,"ethics","01-average-and-subgroup-errors.png")

# ETHICS 02: same 80% accuracy, unequal type of mistake.
# Rows Actual needs support/not, columns predicted support/not.
matrices=[np.array([[34,16],[4,46]]),np.array([[46,4],[16,34]])]
fig=plt.figure(figsize=(13,7.3))
heading(fig,"04  /  02","Same accuracy. Different consequences.","Two fictional groups  /  each has 50 students who need support and 50 who do not")
axes=fig.subplots(1,2);fig.subplots_adjust(left=.095,right=.95,bottom=.24,top=.74,wspace=.35)
for ax,m,name in zip(axes,matrices,["Group A","Group B"]):
    # Distinct cells: errors are pink, correct predictions dark cyan.
    for i in range(2):
        for j in range(2):
            col=CYAN if i==j else PINK
            ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,color=col,alpha=.25 if i==j else .48))
            ax.text(j,i-.05,str(m[i,j]),ha="center",va="center",fontsize=29,color=col,weight="bold")
            ax.text(j,i+.25,["True positive","False negative","False positive","True negative"][i*2+j],ha="center",color=TEXT,fontsize=10)
    acc=(m[0,0]+m[1,1])/m.sum();fnr=m[0,1]/m[0].sum();fpr=m[1,0]/m[1].sum()
    assert np.isclose(acc,.8)
    ax.set(xlim=(-.5,1.5),ylim=(1.5,-.5));ax.set_aspect("equal");ax.set_xticks([0,1],["Support","No support"]);ax.set_yticks([0,1],["Needs support","Does not need"])
    ax.tick_params(length=0);ax.set_xlabel("Predicted");ax.set_ylabel("Actual")
    ax.set_title(name+"  /  80% accuracy",loc="left",weight="bold",fontsize=15,pad=12)
    ax.text(.5,-.24,f"MISSED SUPPORT {fnr:.0%}  |  FALSE ALERT {fpr:.0%}",transform=ax.transAxes,ha="center",family="monospace",fontsize=10,weight="bold",color=PINK)
fig.text(.075,.083,"False negative = a student who needs support is missed.  False positive = an unnecessary alert.",color=MUTED,fontsize=11)
foot(fig,"SYNTHETIC CLASSIFICATION EXAMPLE  •  Accuracy is identical; false-negative and false-positive rates are not.")
save(fig,"ethics","02-same-accuracy-different-harms.png")
