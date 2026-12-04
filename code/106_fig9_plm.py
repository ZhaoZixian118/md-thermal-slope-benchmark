#!/usr/bin/env python3
"""Figure 9: fast controls, ESM-2 scale, 3D inverse folding and dual-pool fusion.

Panel a: Domainome AUROC ladder (12 scores; tie-aware).
Panel b: ESM-2 35M entropy vs 320 K RMSF rank (661 sites, 18,285 background).
Panels c,d: zero-parameter rank-average fusion vs overwriting distillation on
Domainome (tie-aware) and ProTherm |ddG|>=1.0 (legacy; Table S12 convention).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 7.0, "axes.labelsize": 7.2, "axes.titlesize": 8.0,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.4, "legend.fontsize": 6.2,
    "axes.edgecolor": "#475569", "axes.linewidth": 0.7,
    "xtick.color": "#334155", "ytick.color": "#334155",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_STATIC="#0F4C81"; C_PLM="#0D9488"; C_MD="#D97706"; C_SLOPE="#B45309"
C_RED="#C0392B"; C_SUP="#475569"; C_GRID="#E2E8F0"
C_MPNN="#1E8449"; C_650="#EB984E"
C_DANCE="#8B5E83"; C_A1="#0B6E69"; C_A2="#67B7B1"; C_B1="#5B3A70"; C_B2="#AE8FBF"

fig = plt.figure(figsize=(6.5, 5.75), dpi=300, facecolor="white")
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.10, 0.90], height_ratios=[1.18, 0.82],
              left=0.165, right=0.985, top=0.885, bottom=0.095, wspace=0.34, hspace=0.55)

# ---------------- panel a
ax = fig.add_subplot(gs[0,0])
items = [
    ("Linear probe*", 0.904, 0.853, 0.945, "sup"),
    ("RSA", 0.863, 0.838, 0.890, "static"),
    ("ProteinMPNN (bb)", 0.806, 0.769, 0.842, "mpnn"),
    ("ESM-2 35M", 0.802, 0.718, 0.867, "plm"),
    ("320 K RMSF", 0.761, 0.712, 0.806, "md"),
    ("ESM-2 PC1", 0.747, 0.651, 0.825, "plm"),
    ("Kyte–Doolittle", 0.736, 0.684, 0.787, "static"),
    ("ESM-2 650M", 0.689, 0.596, 0.762, "plm"),
    ("ESM-2 WT NLL", 0.680, 0.609, 0.753, "plm"),
    ("SeqDance", 0.676, 0.602, 0.746, "md"),
    ("Thermal slope", 0.644, 0.564, 0.728, "slope"),
    ("ESMDance", 0.596, 0.523, 0.671, "md"),
]
cmap={"sup":C_SUP,"static":C_STATIC,"plm":C_PLM,"md":C_MD,"slope":C_SLOPE,
      "mpnn":C_MPNN,"m650":C_650}
y=np.arange(len(items))[::-1]
ax.axvline(.5,color="#94A3B8",ls="--",lw=.8,zorder=1)
ax.grid(axis="x",color=C_GRID,lw=.5,zorder=0)
for i,(lab,val,lo,hi,cat) in enumerate(items):
    c=cmap[cat]; yi=y[i]
    if cat=="sup":
        ax.plot([lo,hi],[yi,yi],color=c,ls="--",lw=1.0,zorder=3)
        ax.plot(val,yi,"o",mfc="white",mec=c,mew=1.2,ms=4.2,zorder=4)
    else:
        ax.errorbar(val,yi,xerr=[[val-lo],[hi-val]],fmt="o",color=c,ms=4.0,
                    elinewidth=1.0,capsize=1.8,capthick=.7,zorder=4)
    ax.text(hi+.012,yi,f"{val:.3f}",fontsize=5.9,color=c,va="center",ha="left")
ax.set_yticks(y); ax.set_yticklabels([x[0] for x in items],fontsize=6.2)
ax.set_xlim(.47,1.19); ax.set_xticks([.5,.6,.7,.8,.9]); ax.set_ylim(-.8,11.9)
ax.set_xlabel("Oriented AUROC (Domainome, 661 sites)")
ax.set_title("Fast controls (Domainome)",fontweight="bold",pad=10,loc="left",fontsize=7.6)
ax.text(-.42,1.02,"a",transform=ax.transAxes,fontsize=10,fontweight="bold",va="bottom")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.text(.50,-.55,"* supervised, cross-validated",fontsize=5.4,color=C_SUP,style="italic")


# ---------------- panel b
axb = fig.add_subplot(gs[0,1])
df = pd.read_csv("results/figure_data/entropy_rmsf_points.tsv",sep="\t")
site = pd.read_csv("results/figure_data/site_table_661.tsv",sep="\t")
x=df["esm2_rank"].to_numpy(); yr=df["rmsf320_rank"].to_numpy()
pos=df["is_positive"].to_numpy().astype(bool)
rhos=[spearmanr(g["esm2_rank"],g["rmsf320_rank"]).statistic for _,g in df.groupby("domain") if len(g)>=10]
rmed=float(np.median(rhos))
axb.hexbin(x,yr,gridsize=18,cmap="Greys",mincnt=1,extent=[0,1,0,1],alpha=.82,linewidths=.2,edgecolors="#E2E8F0",zorder=2)
neg=site[site["is_positive"].astype(int)==0]
axb.scatter(neg["esm2_rank"],neg["rmsf320_rank"],s=8,facecolors="none",edgecolors="#94A3B8",lw=.3,alpha=.7,zorder=3)
axb.scatter(x[pos],yr[pos],s=9,facecolors=C_RED,edgecolors="white",lw=.3,alpha=.9,zorder=4)
axb.axhline(.5,color="#CBD5E1",ls=":",lw=.7); axb.axvline(.5,color="#CBD5E1",ls=":",lw=.7)
axb.text(.04,.95,f"Within-domain\nmedian ρ = {rmed:+.2f}\n({len(x):,} sites)",transform=axb.transAxes,
         fontsize=5.8,va="top",ha="left",linespacing=1.12,
         bbox=dict(boxstyle="round,pad=.22",fc="white",ec="#CBD5E1",lw=.6,alpha=.95),zorder=5)
axb.set_xlim(0,1); axb.set_ylim(0,1); axb.set_xticks([0,.5,1]); axb.set_yticks([0,.5,1])
axb.set_xlabel("ESM-2 35M entropy rank"); axb.set_ylabel("320 K RMSF rank")
axb.set_title("Entropy vs RMSF",fontweight="bold",pad=10,loc="left",fontsize=7.6)
axb.text(-.18,1.02,"b",transform=axb.transAxes,fontsize=10,fontweight="bold",va="bottom")
axb.spines["top"].set_visible(False); axb.spines["right"].set_visible(False)

# ---------------- panels c/d
fusion = {
 "Domainome": {"dance":(.597,.525,.675),"a1_35":(.844,.797,.885),"a2_35":(.793,.718,.851),
               "a1_650":(.776,.713,.831),"a2_650":(.724,.645,.790)},
 "ProTherm": {"dance":(.641,.567,.692),"a1_35":(.631,.526,.701),"a2_35":(.630,.513,.697),
              "a1_650":(.717,.667,.758),"a2_650":(.716,.663,.762)},
}
labels=["ESMDance","A1 35M +RMSF","A2 35M +SeqDance","A1 650M +RMSF","A2 650M +SeqDance"]
keys=["dance","a1_35","a2_35","a1_650","a2_650"]
cols=[C_DANCE,C_A1,C_A2,C_B1,C_B2]
for bi,(pool,title) in enumerate((("Domainome","Domainome (18p, 661s)"),("ProTherm","ProTherm |ΔΔG| ≥ 1.0 (22p, 374s)"))):
    axf=fig.add_subplot(gs[1,bi]); d=fusion[pool]
    xx=np.arange(5); vals=[d[k][0] for k in keys]
    los=[d[k][1] for k in keys]; his=[d[k][2] for k in keys]
    for i,(v,lo,hi,c) in enumerate(zip(vals,los,his,cols)):
        axf.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt="o",color=c,ms=5.0,
                     elinewidth=.9,capsize=2.0,capthick=.7,zorder=4)
        axf.text(i,hi+0.012,f"{v:.3f}",ha="center",va="bottom",fontsize=5.8,
                 color=c,fontweight="bold",zorder=5)
    base=0.761 if pool=="Domainome" else 0.696
    axf.axhline(base,color=C_MD,ls="--",lw=.8,zorder=2)
    axf.set_xticks(xx); axf.set_xticklabels(labels,fontsize=5.9,rotation=20,ha="right",rotation_mode="anchor")
    axf.set_xlim(-.45,4.85)
    axf.set_ylim(.46,.935); axf.set_yticks([.5,.6,.7,.8,.9])
    axf.set_ylabel("Oriented AUROC")
    axf.set_title(title,fontweight="bold",pad=4,loc="left",fontsize=7.0)
    axf.text(-.20,1.02,"cd"[bi],transform=axf.transAxes,fontsize=10,fontweight="bold",va="bottom")
    axf.spines["top"].set_visible(False); axf.spines["right"].set_visible(False)


handles=[
 Line2D([0],[0],marker="o",color="w",mfc=C_STATIC,ms=5,label="Static"),
 Line2D([0],[0],marker="o",color="w",mfc=C_PLM,ms=5,label="Zero-shot pLM"),
 Line2D([0],[0],marker="o",color="w",mfc=C_MPNN,ms=5,label="3D inverse folding"),
 Line2D([0],[0],marker="o",color="w",mfc=C_MD,ms=5,label="MD / surrogate"),
 Line2D([0],[0],marker="o",color="w",mfc=C_SLOPE,ms=5,label="Thermal slope"),
 Line2D([0],[0],color=C_MD,ls="--",lw=.9,label="320 K RMSF"),
]
fig.legend(handles=handles,loc="upper center",ncol=6,frameon=True,facecolor="#F8FAFC",
           edgecolor="#CBD5E1",framealpha=1,bbox_to_anchor=(.54,1.005),columnspacing=.9,handletextpad=.3,fontsize=5.8)
fig.savefig("figures/fig9_plm_objective_mismatch.pdf",dpi=300)
fig.savefig("figures/fig9_plm_objective_mismatch.png",dpi=600)
plt.close(fig)
print("wrote figures/fig9_plm_objective_mismatch.pdf/.png")
