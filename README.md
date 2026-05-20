# EM Algorithm: Topic Modeling and Image Segmentation

Expectation-Maximization algorithm implemented from scratch in Python/NumPy — applied to two domains: latent topic modeling over text/code data, and Gaussian Mixture Model image segmentation.

**[Topic Model Notebook](Assignments/EMTopicModel.ipynb)** · **[Segmentation Notebook](Assignments/EMSegmentation.ipynb)** · Part of [Machine-Learning-in-Python](https://github.com/mohassan99/Machine-Learning-in-Python) · UIUC MCS-DS

---

## What this demonstrates

The EM algorithm is a general-purpose approach for maximum likelihood estimation when the data has latent (unobserved) structure. Two implementations:

### W10 — EM for Topic Modeling
Unsupervised discovery of latent topics from a corpus of documents (or, equivalently, from a collection of coded records like ICD claims).

**E-step:** compute the posterior probability that each document belongs to each topic, given current topic-word distributions.
**M-step:** update topic-word distributions by re-weighting word counts by the posterior topic assignments.

Iterates until convergence. Output: K topics, each a distribution over vocabulary; each document represented as a mixture of topics.

This is the probabilistic foundation underlying the CONTENT readmission model (see [DL4Health-CONTENT-Readmission](https://github.com/mohassan99/DL4Health-CONTENT-Readmission)) — where ICD/procedure codes play the role of "words" and patient records play the role of "documents."

### W11 — EM for Gaussian Mixture Models (Image Segmentation)
Fits a K-component Gaussian Mixture Model to pixel intensity data.

**E-step:** compute posterior probability that each pixel belongs to each Gaussian component.
**M-step:** update component means, covariances, and mixing weights using the posterior responsibilities.

Output: K segments, each corresponding to a distinct pixel intensity cluster — used here for image segmentation, but directly analogous to member cohort segmentation in healthcare.

---

## Relevance to healthcare payer ML

| Use case | How EM applies |
|---|---|
| **Member segmentation** | GMM over claims features discovers natural utilization cohorts without labels |
| **Claims-based feature engineering** | Topic model over ICD/CPT codes produces low-dimensional member representations for downstream risk models |
| **Readmission / risk model inputs** | Topic distributions as features — the CONTENT model architecture |
| **Population health stratification** | Unsupervised cohort discovery for targeted care management programs |

---

## Skills demonstrated
`Python` · `NumPy` · `Expectation-Maximization` · `Topic Modeling` · `Gaussian Mixture Models` · `Unsupervised Learning` · `Probabilistic ML` · `Member Segmentation` · `Feature Engineering`

## Course
Applied Machine Learning · University of Illinois Urbana-Champaign · MCS-DS (School of Engineering)
