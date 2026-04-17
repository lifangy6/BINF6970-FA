# BINF6970 Final Assignment


## Problem 1: Predicting Frailty Status in Aging Populations


### 1. Introduction

This analysis uses data from the Canadian Longitudinal Study on Aging (CLSA) to develop and compare machine learning models for predicting frailty status (Frail vs. Non-frail) in older adults. Each participant is characterised by 30 clinical and proteomic predictors (X1–X30). Five model families are evaluated: elastic net (encompassing Lasso and Ridge), k-nearest neighbours (KNN), a fully grown classification tree (CART), a support vector machine (SVM), and a random forest. All models are trained on `trainset.csv` (n = 484) and evaluated on the held-out `testset.csv` (n = 85). Quadratic effects of all covariates are explored to assess whether non-linear contributions improve prediction.

### 2. Data Preparation and Exploration

The training set (484 observations; 39% Frail) and test set (85 observations; 29% Frail) reflect moderate class imbalance, with no missing values. The outcome variable was recoded from "Non-frail" to "Non\_frail" to satisfy `caret`'s requirement for valid R variable names in class probability columns. Predictors were centred and scaled for distance- and margin-based models (KNN, SVM, and elastic net), which are sensitive to feature magnitude; tree-based models (CART and random forest) are scale-invariant and received the raw feature matrices.

Figure 1 shows the marginal predictor distributions by frailty status. Clear distributional separation is visible for X1–X4, X21, X23, X24, and X28, suggesting strong marginal associations with frailty. Predictors such as X10, X15, and X20 show heavy overlap, motivating a multivariate approach.

![](figures/p1_fig1_eda_density.png)

**Figure 1: Predictor distributions by frailty status.** Density plots for all 30 predictors (Non-frail = teal; Frail = purple). Predictors with clear group separation (e.g., X1–X4, X23, X28) suggest strong marginal associations with frailty; those with heavy overlap (e.g., X10, X15, X20) have limited individual discriminating power.

### 3. Feature Engineering: Quadratic Effects

Squared terms X1²–X30² were appended to the original 30 predictors, yielding a 60-feature expanded matrix passed to the elastic net, KNN, and SVM. CART and random forest received only the original 30 predictors, as tree-based methods capture non-linearity intrinsically through recursive splits.

### 4. Model Training

All models were tuned via 10-fold cross-validation (CV) on the training set using AUC as the criterion, which is threshold-independent and robust to class imbalance.

#### 4.1 Elastic Net

A grid search over α ∈ {0, 0.1, …, 1.0} was conducted with folds held fixed across all α values — following the course approach to prevent fold-level variability from confounding the α search. For each α, `cv.glmnet` selected the optimal λ. The optimal parameters were **α = 0.1, λ = 0.0134** (CV-AUC = 0.9936). The near-Ridge penalty suggests many predictors contribute collectively rather than a sparse subset dominating.

![](figures/p1_fig2_enet_alpha.png)

**Figure 2: Elastic net CV-AUC as a function of α.** CV-AUC peaks at α = 0.1 (dashed line) and declines monotonically toward Lasso (α = 1), confirming that mild shrinkage with minimal variable selection is preferred.

#### 4.2 KNN

Predictors were centred and scaled prior to fitting. The optimal number of neighbours was **k = 27** (CV-AUC = 0.9893), tuned over odd values from 3 to 31.

![](figures/p1_fig3_knn_k.png)

**Figure 3: KNN cross-validated AUC as a function of k.** AUC rises steeply for small k and stabilises around k = 11–27. The optimal k = 27 (dashed line) reflects a smooth decision boundary for this dataset.

#### 4.3 CART

The tree was grown to maximum depth with no pruning (cp = 0, minsplit = 2), yielding 17 terminal leaves. The root split on **X8 ≥ 0.049** separates a predominantly Non-frail branch (89% Non-frail, 40% of training data) from a predominantly Frail branch (95% Frail, 60% of training data)

![](figures/p1_fig4_cart_tree.png)

**Figure 4: Fully grown CART (top four levels shown).** The root split on X8 ≥ 0.049 partitions the training data into a predominantly Non-frail branch (left; 40% of data) and a predominantly Frail branch (right; 60% of data). Node shading reflects the majority class; class probabilities and sample percentages are shown within each node.

#### 4.4 SVM

An RBF kernel SVM was fitted with predictors centred and scaled. The RBF kernel was chosen as it can learn non-linear decision boundaries without requiring explicit polynomial expansion. Cost C and kernel width σ were tuned jointly via 10-fold CV over a grid of 8 logarithmically spaced C values (ranging from 0.25 to 32) with σ estimated automatically via the `kernlab` sigest heuristic at each C. Optimal parameters: **C = 2, σ = 0.029**.

#### 4.5 Random Forest

The number of split variables (mtry) was tuned over {4, 8, 12, 16, 20} with 500 trees. The optimal **mtry = 4**, which further decorrelates trees in this 60-feature space.

### 5. Test Set Evaluation

**Table 1: Test set performance of all five models ranked by AUC.** AUC is the primary criterion as it evaluates discrimination across all thresholds, independent of class imbalance. F1 is reported alongside as a complementary metric: while AUC captures overall discriminative ability, F1 reflects the class-imbalance-adjusted trade-off between precision and recall at the default 0.5 threshold. The elastic net (bold) achieves the highest overall performance.

| Model | AUC | Accuracy | Sensitivity | Specificity | F1 |
|:------|----:|---------:|------------:|------------:|---:|
| **Elastic Net** | **1.000** | **0.988** | **1.000** | **0.960** | **0.992** |
| SVM | 0.999 | 0.977 | 0.967 | 1.000 | 0.983 |
| KNN | 0.994 | 0.941 | 1.000 | 0.800 | 0.960 |
| Random Forest | 0.992 | 0.941 | 0.950 | 0.920 | 0.958 |
| CART | 0.922 | 0.906 | 0.883 | 0.960 | 0.930 |

**Table 2: Confusion matrices for all five models.** Rows = predicted class; columns = true class (Non-frail: n = 60; Frail: n = 25).

| Model | Predicted | Non-frail (true) | Frail (true) |
|:------|:----------|----------------:|------------:|
| Elastic Net | Non-frail | 58 | 0 |
| | Frail | 2 | 25 |
| SVM | Non-frail | 60 | 2 |
| | Frail | 0 | 23 |
| KNN | Non-frail | 48 | 0 |
| | Frail | 12 | 25 |
| Random Forest | Non-frail | 55 | 3 |
| | Frail | 5 | 22 |
| CART | Non-frail | 57 | 4 |
| | Frail | 3 | 21 |

![](figures/p1_fig5_roc_curves.png)

**Figure 5: ROC curves on the held-out test set.** The elastic net achieves a perfect AUC of 1.0, followed by SVM (0.999), KNN (0.994), random forest (0.992), and CART (0.922). The dashed diagonal represents a random classifier.

![](figures/p1_fig6_model_comparison.png)

**Figure 6: Model comparison across AUC, sensitivity, and specificity.** Models are ordered by AUC. KNN and elastic net achieve perfect sensitivity (1.0), but KNN sacrifices specificity (0.80); the SVM achieves perfect specificity (1.0) at the cost of slightly lower sensitivity (0.97). F1 scores, which additionally account for precision, are reported in Table 1.

### 6. Variable Importance and Quadratic Effects

#### 6.1 Random Forest Importance

The top 20 features by Gini impurity are shown in Figure 7. Of the top 10, five are quadratic terms (X23\_sq, X8\_sq, X24\_sq, X28\_sq, X21\_sq). The paired ranking of both X23 and X23\_sq, and X28 and X28\_sq, suggests these predictors have non-linear relationships with frailty beyond what their linear terms capture.

![](figures/p1_fig7_rf_importance.png)

**Figure 7: Random forest variable importance — top 20 predictors.** Features are ranked by scaled mean decrease in Gini impurity. Purple = quadratic terms (\_sq); teal = linear terms. Five of the top 10 are quadratic, confirming meaningful non-linear predictive signal.

#### 6.2 Elastic Net Coefficients

The model retained 50 non-zero coefficients (10 positive, 40 negative), including 26 quadratic terms. The two largest positive coefficients are X20\_sq (196.4) and X10\_sq (107.1); the largest negative coefficient is X15\_sq (−1208.1), indicating a strong protective quadratic effect of X15. The dominance of quadratic terms in both directions confirms that polynomial expansion meaningfully improved the model.

![](figures/p1_fig8_enet_coefficients.png)

**Figure 8: Elastic net non-zero coefficients split by direction.** Left: positive coefficients (higher frailty odds; purple). Right: negative coefficients (lower frailty odds; teal). Of 50 retained coefficients, 26 are quadratic. The largest positive predictor is X20\_sq (196.4); the largest negative is X15\_sq (−1208.1).

### 7. Discussion and Recommendation

The **elastic net** is recommended as the best model (AUC = 1.000, sensitivity = 1.000, specificity = 0.960, F1 = 0.992). It identified every frail individual in the test set with zero false negatives — a clinically important property since missed frail cases may forgo timely intervention. Beyond predictive performance, the elastic net offers several practical advantages over the other models. Unlike CART and random forest, it produces calibrated probability scores and an explicit set of coefficients, enabling direct inspection of which predictors drive the classification. Unlike plain logistic regression, its penalisation handles the multicollinearity that is likely present among 60 correlated features (30 original predictors plus their squares). Unlike SVM, it remains interpretable in clinical settings where understanding predictor contributions is as important as predictive accuracy. The near-Ridge penalty (α = 0.1) and retention of 26 quadratic terms confirm that frailty prediction benefits from dense, non-linear feature contributions rather than sparse selection.

The SVM is a strong alternative (AUC = 0.999) with perfect specificity, but its two false negatives are a disadvantage in screening contexts. KNN and random forest offer balanced performance; CART is the weakest, as expected for a single unpruned tree with limited probability resolution.

**Caution:** The near-perfect metrics should be interpreted carefully given the small test set (n = 85, 25 frail cases). Results may not generalise, and external validation on a larger cohort is recommended before clinical deployment. The anonymised predictors (X1–X30) also preclude direct biomarker interpretation; linking features to named measurements would be essential for clinical translation.


## Problem 2: Survival Analysis of COVID-19 Outcomes

### 1. Introduction

This analysis investigates clinical and immunological predictors of time to death in 92 COVID-19-positive patients. The dataset contains repeated plasma cytokine measurements collected at multiple time points post first positive test, alongside clinical metadata including age, sex, comorbidities, and hospitalization outcomes. Survival analysis is used to characterise the time-to-death distribution and identify variables significantly associated with mortality.

### 2. Survival Time and Censoring Definition

The dataset is longitudinal: each patient contributes between one and four plasma samples collected at different days post first positive test. For survival analysis, one observation per patient was required, obtained by taking the last recorded time point per patient.

**Survival time** is defined as the number of days elapsed from the date of first symptoms or positive test (start time) to death or last follow-up (event time). The variable `Date.Post.Positive` directly records the number of days post first positive test for each sample, and is equivalent to computing the difference between the event date and the start date. Accordingly, survival time is set to the maximum `Date.Post.Positive` per patient, representing the last observed follow-up day. Because no separate death date is recorded, this last observation day serves as the event time for deceased patients and as the censoring time for survivors.

**Event indicator:** `event = 1` if the patient died during the observation period (`Death == "Yes"`); `event = 0` if the patient was alive at last follow-up (right-censored). Right-censoring is appropriate here — patients who recovered or were discharged contribute partial information up to their last observation, but their ultimate outcome is unknown beyond that point.

Cytokine measurements were averaged across all visits per patient to capture overall inflammatory burden rather than a single potentially noisy time point. One limitation of this survival time definition is that for deceased patients, the event time is approximated by the day of their last recorded sample rather than a confirmed death date, as no separate death date variable is available in the dataset. This may slightly underestimate survival time if a patient died after their last sample collection.

**Table 1: Cohort descriptive summary (N = 92 patients).** The cohort is predominantly older (mean age 66.5 years; 66% aged ≥60) with equal sex distribution (50% male) and high prevalence of hypertension (51%) and diabetes (38%), consistent with a hospitalised population. ICU admission (36%) and intubation (21%) rates confirm the severity of illness. The median IL-6 of 33.9 pg/mL is substantially elevated above the healthy baseline (typically <7 pg/mL), indicating systemic inflammation across the cohort.

| Characteristic | Value |
|:---------------|------:|
| N patients | 92 |
| Deaths (events) | 11 |
| Censored | 81 |
| Median follow-up (days) | 10.5 |
| Mean age (years) | 66.5 |
| Male (%) | 50.0 |
| Age ≥60 (%) | 66.3 |
| ICU admission (%) | 35.9 |
| Intubation (%) | 20.7 |
| Diabetes (%) | 38.0 |
| Hypertension (%) | 51.1 |
| Median IL-6 (pg/mL) | 33.9 |

### 3. Kaplan–Meier Survival Analysis

A Kaplan–Meier (KM) estimator was applied to the full cohort to characterise the overall survival function. The KM estimator is non-parametric and accounts for right-censored observations by updating the at-risk set at each event time.

![](figures/p2_fig1_km_overall.png)

**Figure 1: Kaplan–Meier survival curve for the full COVID-19 cohort (N = 92).** The shaded region is the 95% pointwise confidence interval. The dashed horizontal line marks the 50% survival threshold. Tick marks indicate censored observations.

**Table 2: KM summary statistics for the full cohort.**

| N patients | Events (deaths) | Censored | Median survival | 95% CI |
|:----------:|:---------------:|:--------:|:---------------:|:------:|
| 92 | 11 | 81 | Not reached | — |

The median survival time is not estimable: the survival curve never crosses the 0.50 threshold because fewer than 50% of patients experienced the event (death) within the observation period. This is not an error — it reflects the low event rate (11/92, 12%) and short follow-up window, and is the correct reporting when the KM estimate does not reach 0.50. The curve remains well above 0.50 throughout the entire 22-day window. The step-downs represent the 11 observed deaths, with the first drops appearing around day 5–6. The at-risk table reveals that the rapid decline from 92 patients at day 0 to just 8 by day 20 is driven almost entirely by censoring rather than deaths, as most non-deceased patients completed their last follow-up visit and exited the study. The confidence band widens substantially after day 16 as fewer than 22 patients remain at risk.

### 4. Group Comparisons and Log-Rank Tests

KM curves were stratified by four clinically relevant variables: ICU admission, age group (<60 vs. ≥60 years), sex, and IL-6 level (high vs. low, split at cohort median). The log-rank test formally compared survival distributions between groups.

![](figures/p2_fig2_km_icu.png)

**Figure 2: KM curves stratified by ICU admission status.** The p-value is from the log-rank test.

The log-rank test for ICU admission yields p = 1.00, indicating no detectable difference in survival. This counterintuitive result is explained by curve crossing around day 16 — the No ICU group drops below the ICU group — which causes the log-rank statistic to cancel out. The at-risk table reveals severe differential censoring: the No ICU group shrinks from 59 to just 1 patient by day 20 due to early discharge, while the ICU group retains 7. The crossing is therefore a censoring artefact rather than a true survival paradox.

![](figures/p2_fig3_km_age.png)

**Figure 3: KM curves stratified by age group (<60 vs. ≥60 years).**

Patients aged ≥60 show a lower survival trajectory than those aged <60, with the curves separating after day 5. The log-rank test yields p = 0.056, borderline significant — just missing the conventional α = 0.05 threshold. This is the strongest signal among the four stratifications and is consistent with the well-established role of age as a primary COVID-19 mortality risk factor. The lack of formal significance is attributable to low statistical power (11 events) rather than absence of a true effect. Note that the <60 group retains only 1 patient at risk by day 20, causing the confidence interval to extend steeply toward zero at the right edge of the figure — this is a visual artefact of the small at-risk set rather than an indication that survival deteriorates in that group.

![](figures/p2_fig4_km_sex.png)

**Figure 4: KM curves stratified by sex.**

The survival curves for male and female patients overlap substantially throughout the observation window (log-rank p = 0.676). There is no evidence of a sex difference in survival in this cohort, though the small event count provides insufficient power to detect modest sex-based differences reported in larger studies.

![](figures/p2_fig5_km_il6.png)

**Figure 5: KM curves stratified by IL-6 level (high vs. low, split at cohort median).** IL-6 is a key mediator of cytokine storm in severe COVID-19.

Patients with above-median IL-6 show a lower survival trajectory in the expected direction — the reference Ratios sheet reports a Death ratio of 3.44 for IL-6. However, the log-rank test does not reach significance (p = 0.105), again consistent with the study being underpowered.

**Table 3: Log-rank test results for each stratification variable.**

| Stratification variable | Chi-squared | df | p-value |
|:------------------------|------------:|---:|--------:|
| ICU Admission (Yes vs. No) | 0.000 | 1 | 0.9959 |
| Age Group (≥60 vs. <60 years) | 3.655 | 1 | 0.0559 |
| Sex (Male vs. Female) | 0.174 | 1 | 0.6762 |
| IL-6 Level (High vs. Low) | 2.629 | 1 | 0.1049 |

None of the four stratifications reach statistical significance at α = 0.05. Age group produces the closest result (χ² = 3.655, p = 0.056), consistent with the clinical importance of age in COVID-19 prognosis. The non-significant results for sex (p = 0.676) and IL-6 (p = 0.105) are consistent with the study being underpowered: with only 11 events, the minimum detectable hazard ratio at 80% power is large, and clinically meaningful differences may go undetected.

### 5. Cox Proportional Hazards Model

#### 5.1 Model Selection

The Cox proportional hazards model extends the log-rank analysis by allowing simultaneous adjustment for multiple predictors. It models the hazard function as $h(t) = h_0(t) \exp(\beta_1 x_1 + \beta_2 x_2 + \cdots)$, where the proportional hazards assumption requires hazard ratios to be constant over time.

Although the assignment suggested including several variables such as age, sex, comorbidities, and multiple cytokines (e.g., IL-6, TNF-α, IL-17A), this specification was not achievable with the available data. With only 11 observed deaths, the events-per-variable (EPV) rule of thumb requires at least 10 events per predictor, limiting the model to at most 1–2 predictors. Fitting the suggested 13-predictor model was attempted but produced completely unreliable estimates (concordance = 1, hazard ratios on the order of $10^{88}$–$10^{224}$) due to perfect separation — a known failure mode when EPV is far below the minimum threshold. That model is not reported. The departure from the suggested specification is therefore statistically necessary, not a choice.

Instead, a principled reduced model was fitted: **Age** was fixed as the first predictor based on two justifications — it was the only variable approaching significance in the log-rank test (p = 0.056) and is the most consistently established clinical risk factor for COVID-19 mortality in the literature. A second predictor was selected by systematically fitting all nine available log-transformed cytokines paired with Age and comparing models by AIC. Cytokines were log(x + 1)-transformed to reduce right-skewness and handle zero values.

**Table 4: AIC-based model selection — Age paired with each cytokine candidate.** Lower AIC indicates better model fit. Age-only baseline included for reference.

| Model | Concordance | AIC | HR (cytokine) | p (cytokine) |
|:------|:-----------:|----:|:-------------:|:------------:|
| **Age + log_IL10** | **0.860** | **55.57** | **2.973** | **0.0086** |
| Age + log_MIP3a | 0.858 | 59.18 | 1.555 | 0.0410 |
| Age + log_IP10 | 0.850 | 59.71 | 2.275 | 0.0806 |
| Age + log_PTX3 | 0.884 | 59.75 | 2.501 | 0.0908 |
| Age + log_IL18 | 0.854 | 60.05 | 3.102 | 0.0934 |
| Age + log_IL17A | 0.835 | 60.38 | 2.311 | 0.0509 |
| Age only | 0.809 | 61.28 | — | — |
| Age + log_IL6 | 0.841 | 61.40 | 1.345 | 0.1521 |
| Age + log_TNFa | 0.823 | 61.52 | 1.365 | 0.1458 |
| Age + log_MCP1 | 0.825 | 61.77 | 1.613 | 0.2078 |

**Age + log_IL10 has the lowest AIC by 3.6 units** over the next best model (Age + log_MIP3a, ΔAIC = 3.6), a difference conventionally considered meaningful (>2). It also achieves the second-highest concordance (0.860) and log_IL10 is the only cytokine individually significant at p < 0.05 (p = 0.009). This model is selected as the final model. IL-10 is an anti-inflammatory cytokine paradoxically elevated in severe COVID-19, where it reflects immune dysregulation rather than protection — consistent with a Death ratio of 2.57 in the reference Ratios sheet.

#### 5.2 Final Model: Age + log_IL10

![](figures/p2_fig6_cox_forest.png)

**Figure 6: Forest plot of hazard ratios from the final Cox PH model (Age + log IL-10).** Points represent estimated HRs; horizontal lines are 95% CIs. HRs > 1 indicate increased hazard (shorter survival). Predictors whose CI excludes 1 are statistically significant at α = 0.05.

**Table 5: Final Cox PH model — hazard ratios, 95% CIs, and p-values.**

| Predictor | HR | 95% CI Lower | 95% CI Upper | p-value |
|:----------|---:|-------------:|-------------:|--------:|
| Age (per year) | 1.084 | 1.006 | 1.169 | 0.0353 |
| log(IL-10 + 1) | 2.973 | 1.318 | 6.703 | 0.0086 |

Both predictors are statistically significant. Each additional year of age increases the hazard of death by 8.4% (HR = 1.084, 95% CI: 1.006–1.169, p = 0.035), holding IL-10 constant. Each unit increase in log-transformed IL-10 nearly triples the hazard (HR = 2.973, 95% CI: 1.318–6.703, p = 0.009), confirming the role of IL-10 elevation as a marker of immune dysregulation in severe COVID-19. The model concordance of 0.860 indicates good discriminative ability given the small event count.

#### 5.3 Proportional Hazards Assumption

The proportional hazards assumption was assessed using Schoenfeld residuals via `cox.zph()`.

![](figures/p2_fig7_schoenfeld.png)

**Figure 7: Schoenfeld residual plots for Age (individual test p = 0.899) and log_IL10 (individual test p = 0.296).** A flat smooth line indicates no trend over time, consistent with the proportional hazards assumption. The global Schoenfeld test was non-significant (p = 0.553), confirming that the PH assumption holds for the final model.

**Table 6: Schoenfeld residual test for the proportional hazards assumption.**

| Covariate | Chi-sq | df | p-value |
|:----------|-------:|---:|--------:|
| Age | 0.016 | 1 | 0.8990 |
| log_IL10 | 1.091 | 1 | 0.2963 |
| GLOBAL | 1.184 | 2 | 0.5531 |

Non-significant p-values (p > 0.05) for both predictors and in the global test confirm that the proportional hazards assumption is satisfied. The hazard ratios for Age and log_IL10 can therefore be interpreted as constant over the follow-up period.

### 6. Discussion and Conclusion

This survival analysis of 92 COVID-19 patients identified age and IL-10 as the strongest independent predictors of time to death. Overall survival remained above 75% throughout the 22-day observation window, with the median survival time not reached, reflecting the low event rate (11/92, 12%) and short follow-up period. Among the four stratified KM comparisons, age group showed the most signal (log-rank p = 0.056), while ICU admission, sex, and IL-6 level did not reach significance — findings attributable to low statistical power rather than absence of true clinical effects.

The final Cox PH model (Age + log_IL10) was selected via systematic AIC comparison of all Age + cytokine candidate models, avoiding ad hoc predictor selection. Both predictors were individually significant: each additional year of age increased the hazard by 8.4% (HR = 1.084, p = 0.035), and each unit increase in log IL-10 nearly tripled the hazard (HR = 2.973, p = 0.009). IL-10 elevation in severe COVID-19 is a marker of immune dysregulation — the immune system upregulates this anti-inflammatory cytokine in response to the cytokine storm, and its elevation paradoxically signals worse outcomes rather than protection. The proportional hazards assumption was verified and satisfied globally (p = 0.553).

These findings should be interpreted as exploratory. With only 11 events, the study is underpowered for confirmatory inference, confidence intervals are wide, and the selected model requires validation in a larger cohort. Clinically, the results support age-based risk stratification and suggest that early IL-10 monitoring may help identify patients at elevated risk of mortality, potentially enabling earlier escalation to intensive care or targeted immunomodulatory therapy.