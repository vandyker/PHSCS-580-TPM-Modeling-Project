import pandas as pd
import numpy as np

import statsmodels.api as sm
import statsmodels.formula.api as smf

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import pearsonr


# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv("physics_motivation_reasoning.csv")

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns.tolist())


# =====================================================
# VARIABLE LISTS
# =====================================================

imi_vars = [
    "Interest_Enjoyment",
    "Perceived_Competence",
    "Perceived_Choice",
    "Pressure_Tension",
    "IMI_Total"
]

reasoning_vars = [
    "D_A",
    "D_B",
    "D_C",
    "D_D",
    "D_E",
    "D_F",
    "D_G",
    "Reasoning_Total"
]


# =====================================================
# CONVERT TO NUMERIC
# =====================================================

for col in imi_vars + reasoning_vars:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


# =====================================================
# MISSING DATA SUMMARY
# =====================================================

missing_summary = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Percent_Missing":
        (df.isnull().sum() / len(df)) * 100
})

missing_summary.sort_values(
    by="Missing_Count",
    ascending=False,
    inplace=True
)

print("\nMissing Data Summary")
print(missing_summary)

missing_summary.to_csv(
    "project_missing_data_summary.csv"
)


# =====================================================
# DESCRIPTIVE STATISTICS
# =====================================================

desc_stats = df[
    imi_vars + reasoning_vars
].describe()

print("\nDescriptive Statistics")
print(desc_stats)

desc_stats.to_csv(
    "project_descriptive_statistics.csv"
)


# =====================================================
# CORRELATION MATRIX
# PAIRWISE DELETION
# =====================================================

corr_matrix = df[
    imi_vars + reasoning_vars
].corr()

# corr_matrix = df[
#     [
#         "Interest_Enjoyment",
#         "Perceived_Competence",
#         "Perceived_Choice",
#         "Pressure_Tension",
#         "IMI_Total",
#         "Reasoning_Total"
#     ]
# ].corr()

corr_matrix.to_csv(
    "project_correlation_matrix.csv"
)

plt.figure(figsize=(12, 10))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)

plt.title(
    "Motivation and Reasoning Correlation Matrix"
)

plt.tight_layout()

plt.savefig(
    "project_correlation_matrix.png",
    dpi=300
)

plt.close()


# =====================================================
# SIMPLE REGRESSION
# IMI_TOTAL --> REASONING_TOTAL
# =====================================================

simple_df = df[
    [
        "IMI_Total",
        "Reasoning_Total"
    ]
].dropna()

print(
    f"\nSimple Regression N = {len(simple_df)}"
)

X = sm.add_constant(
    simple_df["IMI_Total"]
)

y = simple_df["Reasoning_Total"]

simple_model = sm.OLS(
    y,
    X
).fit()

print("\nSimple Regression")
print(simple_model.summary())

with open(
    "project_simple_regression.txt",
    "w"
) as f:

    f.write(
        simple_model.summary().as_text()
    )


# =====================================================
# MULTIPLE REGRESSION
# IMI COMPONENTS --> REASONING_TOTAL
# =====================================================

multi_df = df[
    [
        "Interest_Enjoyment",
        "Perceived_Competence",
        "Perceived_Choice",
        "Pressure_Tension",
        "Reasoning_Total"
    ]
].dropna()

print(
    f"\nMultiple Regression N = {len(multi_df)}"
)

X_multi = multi_df[
    [
        "Interest_Enjoyment",
        "Perceived_Competence",
        "Perceived_Choice",
        "Pressure_Tension"
    ]
]

X_multi = sm.add_constant(
    X_multi
)

y_multi = multi_df[
    "Reasoning_Total"
]

multi_model = sm.OLS(
    y_multi,
    X_multi
).fit()

print("\nMultiple Regression")
print(
    multi_model.summary()
)

with open(
    "project_multiple_regression.txt",
    "w"
) as f:

    f.write(
        multi_model.summary().as_text()
    )


# =====================================================
# EXPLORATORY REGRESSIONS
# =====================================================

exploratory_results = []

for motivation in imi_vars:

    for reasoning in reasoning_vars:

        temp_df = df[
            [motivation, reasoning]
        ].dropna()

        if len(temp_df) < 5:
            continue

        try:

            X = sm.add_constant(
                temp_df[motivation]
            )

            y = temp_df[reasoning]

            model = sm.OLS(
                y,
                X
            ).fit()

            exploratory_results.append({

                "Motivation_Variable":
                    motivation,

                "Reasoning_Variable":
                    reasoning,

                "N":
                    len(temp_df),

                "Beta":
                    model.params.iloc[1],

                "P_Value":
                    model.pvalues.iloc[1],

                "R2":
                    model.rsquared

            })

        except Exception as e:

            print(
                f"Skipping "
                f"{motivation} vs {reasoning}"
            )

            print(e)

exploratory_df = pd.DataFrame(
    exploratory_results
)

exploratory_df.to_csv(
    "project_exploratory_regressions.csv",
    index=False
)

print(
    "\nTop Exploratory Regressions"
)

if len(exploratory_df) > 0:

    print(
        exploratory_df
        .sort_values(
            by="R2",
            ascending=False
        )
        .head(20)
    )


# =====================================================
# PAIRWISE PEARSON CORRELATIONS
# =====================================================

corr_results = []

for motivation in imi_vars:

    for reasoning in reasoning_vars:

        temp_df = df[
            [motivation, reasoning]
        ].dropna()

        if len(temp_df) < 5:
            continue

        try:

            r, p = pearsonr(
                temp_df[motivation],
                temp_df[reasoning]
            )

            corr_results.append({

                "Motivation_Variable":
                    motivation,

                "Reasoning_Variable":
                    reasoning,

                "N":
                    len(temp_df),

                "Correlation_r":
                    r,

                "P_Value":
                    p

            })

        except Exception as e:

            print(
                f"Skipping "
                f"{motivation} vs {reasoning}"
            )

            print(e)

pairwise_corr_df = pd.DataFrame(
    corr_results
)

pairwise_corr_df.to_csv(
    "project_pairwise_correlations.csv",
    index=False
)


# =====================================================
# OPTIONAL MIXED-EFFECTS MODEL
# =====================================================

if "Student_ID" in df.columns:

    mixed_df = df[
        [
            "Student_ID",
            "IMI_Total",
            "Reasoning_Total"
        ]
    ].dropna()

    if len(mixed_df) > 5:

        mixed_model = smf.mixedlm(
            "Reasoning_Total ~ IMI_Total",
            data=mixed_df,
            groups=mixed_df["Student_ID"]
        ).fit()

        print(
            "\nMixed Effects Model"
        )

        print(
            mixed_model.summary()
        )

        with open(
            "project_mixed_effects_model.txt",
            "w"
        ) as f:

            f.write(
                mixed_model.summary()
                .as_text()
            )

else:

    print(
        "\nStudent_ID column not "
        "found. Skipping "
        "mixed-effects model."
    )


# =====================================================
# ANALYSIS COMPLETE
# =====================================================

print("\nAnalysis Complete.")

print("\nGenerated Files:")

files = [

    "project_missing_data_summary.csv",

    "project_descriptive_statistics.csv",

    "project_correlation_matrix.csv",

    "project_correlation_matrix.png",

    "project_simple_regression.txt",

    "project_multiple_regression.txt",

    "project_exploratory_regressions.csv",

    "project_pairwise_correlations.csv"

]

for file in files:
    print(file)

if "Student_ID" in df.columns:
    print(
        "project_mixed_effects_model.txt"
    )


# %%

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ==========================================
# Create Figure
# ==========================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')


# ==========================================
# Helper Function
# ==========================================

def add_box(x, y, width, height, text,
            color="#D6EAF8",
            fontsize=11):

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.03",
        linewidth=1.5,
        edgecolor="black",
        facecolor=color
    )

    ax.add_patch(box)

    ax.text(
        x + width/2,
        y + height/2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True
    )


# ==========================================
# Nodes
# ==========================================

add_box(
    4.0, 8.0,
    2.0, 1.0,
    "Laboratory\nActivity"
)

add_box(
    0.75, 4.5,
    2.5, 1.2,
    "Intrinsic Motivation\nInventory (IMI)"
)

add_box(
    6.75, 4.5,
    2.5, 1.2,
    "Lab Report"
)

add_box(
    0.75, 1.5,
    2.5, 1.2,
    "Motivation\nScores"
)

add_box(
    6.75, 1.5,
    2.5, 1.2,
    "Reasoning\nRubric Scores"
)

add_box(
    4.0, 0.1,
    2.0, 1.0,
    "Statistical\nAnalysis",
    color="#F9E79F"
)


# ==========================================
# Arrows
# ==========================================

arrowprops = dict(
    arrowstyle="->",
    lw=2
)

# Activity to IMI
ax.annotate(
    "",
    xy=(2.0, 5.7),
    xytext=(4.5, 8.0),
    arrowprops=arrowprops
)

# Activity to Report
ax.annotate(
    "",
    xy=(8.0, 5.7),
    xytext=(5.5, 8.0),
    arrowprops=arrowprops
)

# IMI to Motivation
ax.annotate(
    "",
    xy=(2.0, 2.7),
    xytext=(2.0, 4.5),
    arrowprops=arrowprops
)

# Report to Reasoning
ax.annotate(
    "",
    xy=(8.0, 2.7),
    xytext=(8.0, 4.5),
    arrowprops=arrowprops
)

# Motivation to Analysis
ax.annotate(
    "",
    xy=(4.1, 0.5),
    xytext=(3.25, 2.1),
    arrowprops=arrowprops
)

# Reasoning to Analysis
ax.annotate(
    "",
    xy=(5.9, 0.5),
    xytext=(6.75, 2.1),
    arrowprops=arrowprops
)


# ==========================================
# Title
# ==========================================

plt.title(
    "Study Workflow",
    fontsize=14,
    weight="bold"
)

plt.tight_layout()

# ==========================================
# Save
# ==========================================

plt.savefig(
    "project_workflow_diagram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# %%
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# Strongest Relationships
# ==========================================

labels = [
    "Competence → D_E\n(Evidence-Based Decisions)",
    "Competence → D_F\n(Conclusions & Limits)",
    "Competence → D_C\n(Data Quality & Uncertainty)"
]

correlations = [
    0.318,
    0.198,
   -0.169
]

# ==========================================
# Colors
# ==========================================

colors = [
    "#2E86C1" if r > 0 else "#CB4335"
    for r in correlations
]

# ==========================================
# Plot
# ==========================================

fig, ax = plt.subplots(figsize=(8, 2.5))

bars = ax.barh(
    labels,
    correlations,
    color=colors,
    edgecolor="black"
)

# Reference line at zero

ax.axvline(
    0,
    color="black",
    linewidth=1
)

# Labels on bars

for bar, value in zip(bars, correlations):

    ax.text(
        value + 0.01 if value >= 0 else value - 0.07,
        bar.get_y() + bar.get_height()/2,
        f"{value:.3f}",
        va="center",
        fontsize=10,
        fontweight="bold"
    )

# ==========================================
# Formatting
# ==========================================

ax.set_title(
    "Strongest Motivation–Reasoning Relationships",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel(
    "Pearson Correlation (r)"
)

ax.set_xlim(-0.35, 0.40)

plt.tight_layout()

# ==========================================
# Save
# ==========================================

plt.savefig(
    "project_key_findings_bar_chart.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# %%
