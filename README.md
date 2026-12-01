# Motivation and Experimental Reasoning in Project-Based Physics Laboratories

## Project Overview

This project investigates the relationship between student motivation and experimental reasoning in an introductory calculus-based physics course. The study was conducted in a project-based laboratory environment serving primarily first-year STEM majors. Students completed collaborative laboratory activities throughout the semester, submitted group laboratory reports, and individually completed the Intrinsic Motivation Inventory (IMI).

The goal of the analysis is to explore whether students' motivational experiences during laboratory activities are associated with the quality of experimental reasoning demonstrated in their laboratory work.

### Research Question

**What relationships exist between students’ situational motivation during a laboratory activity and the quality of experimental reasoning demonstrated in that activity’s written report?**

---

## Data Sources

### Intrinsic Motivation Inventory (IMI)

Each student completed an IMI survey following laboratory activities. The following motivation constructs are included in the dataset:

- Interest/Enjoyment
- Perceived Competence
- Perceived Choice
- Pressure/Tension
- IMI Total Score

### Experimental Reasoning Rubric

Laboratory reports were evaluated using a seven-dimension experimental reasoning rubric adapted from principles of the Physics Lab Inventory of Critical Thinking (PLIC).

| Dimension | Description |
|------------|------------|
| D_A | Framing an investigation as a testable model or claim |
| D_B | Evaluating experimental methods, controls, and confounds |
| D_C | Data quality, uncertainty, and evidentiary sufficiency |
| D_D | Data analysis and model comparison |
| D_E | Evidence-based decision making |
| D_F | Conclusions with limits, alternatives, and scope |
| D_G | Scientific communication as reasoning transparency |

A normalized reasoning score (`Reasoning_Total`) was calculated by dividing points earned by total possible points for a given laboratory activity.

---

## Dataset Structure

Each row represents a single student-lab observation.

### Context Variables

| Variable | Description |
|-----------|-------------|
| Lab | Laboratory activity identifier |
| Lab_Type | Type of laboratory activity |
| Group_ID | Laboratory group identifier |
| Cluster_ID | Stable collaboration cluster identifier |
| Group_Stability | Stability classification of the group |

### Motivation Variables

| Variable |
|-----------|
| Interest_Enjoyment |
| Perceived_Competence |
| Perceived_Choice |
| Pressure_Tension |
| IMI_Total |

### Reasoning Variables

| Variable |
|-----------|
| D_A |
| D_B |
| D_C |
| D_D |
| D_E |
| D_F |
| D_G |
| Reasoning_Total |

---

## Analysis Workflow

The analysis pipeline performs the following tasks:

1. Import and clean data
2. Generate descriptive statistics
3. Evaluate missing data patterns
4. Compute correlation matrices
5. Perform pairwise correlation analyses
6. Perform simple linear regression
7. Perform multiple linear regression
8. Perform mixed-effects modeling
9. Generate publication-ready figures

---

## Statistical Methods

### Correlation Analysis

Pearson correlation coefficients are calculated between motivation variables and reasoning variables to identify potential relationships.

### Simple Linear Regression

A simple linear regression model is used to evaluate:

```
Reasoning_Total ~ IMI_Total
```

### Multiple Linear Regression

A multiple regression model evaluates:

```
Reasoning_Total ~
    Interest_Enjoyment +
    Perceived_Competence +
    Perceived_Choice +
    Pressure_Tension
```

### Mixed Effects Model

A mixed-effects model accounts for repeated observations from individual students:

```
Reasoning_Total ~ IMI_Total
```

with student identifier included as a random effect.

---

## Repository Contents

```text
project_root/
│
├── project_analysis.py
├── data/
│   └── project_dataset.csv
│
├── outputs/
│   ├── project_descriptive_statistics.csv
│   ├── project_correlation_matrix.csv
│   ├── project_pairwise_correlations.csv
│   ├── project_simple_regression.txt
│   ├── project_multiple_regression.txt
│   └── project_mixed_effects_model.txt
│
├── figures/
│   ├── project_correlation_matrix.png
│   ├── project_key_findings_bar_chart.png
│   └── project_workflow_diagram.png
│
└── README.md
```

---

## Requirements

This project requires:

```text
Python 3.10+
```

### Python Packages

```text
pandas
numpy
matplotlib
seaborn
scipy
statsmodels
```

Install the required packages with:

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels
```

---

## Running the Analysis

Place the project dataset in the working directory and update the filename in the script if necessary.

Run:

```bash
python project_analysis.py
```

Generated outputs will include:

- Descriptive statistics
- Correlation matrices
- Pairwise correlations
- Regression summaries
- Mixed-effects model output
- Publication-ready figures

---

## Preliminary Status

The analyses currently represent a preliminary subset of the complete study. At the time of repository creation, approximately 5 of 18 laboratory activities had been coded and analyzed. Additional coding and analysis are ongoing.

---

## Data Availability

Student data are not publicly available in order to protect participant privacy and comply with institutional research requirements.

The repository contains analysis code, documentation, and examples of the dataset structure used in the study.

---

## References

Deci, E. L., & Ryan, R. M. (2000). Intrinsic Motivation Inventory (IMI).

Walsh, C., Nair, A., De Leone, C., & collaborators. Physics Lab Inventory of Critical Thinking (PLIC).

Additional project-based learning and physics education research sources are cited within the accompanying poster presentation.

---

## Author

Nathan Van Dyke

Department of Physics

Brigham Young University, Utah

Project completed as part of a Predictive Modeling course.
