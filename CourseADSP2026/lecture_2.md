# Modern Digital Signal Processing
## Chapter 2: Analysis of Discrete Random Signals

> 📖 Textbook: Manolakis, Ingle, Kogon — *Statistical and Adaptive Signal Processing*, Artech House, 2005
>
> Chapters covered: Ch. 3 (Random Variables, Vectors, and Sequences) · §3.5 (Whitening and Innovations) · §3.6 (Principles of Estimation Theory) · §4.1–§4.3 (Linear Signal Models) · §2.4 (Spectral Factorization)

---

## Table of Contents

- [Notation and Variable Definitions](#notation-and-variable-definitions)
  - [Probability and Statistics](#probability-and-statistics)
  - [Random Vectors](#random-vectors)
  - [Random Processes (Sequences)](#random-processes-sequences)
  - [Power Spectral Density and z-Domain](#power-spectral-density-and-z-domain)
  - [Correlation Matrices](#correlation-matrices)
  - [Linear Signal Models](#linear-signal-models)
  - [Estimation Theory](#estimation-theory)
- [§1 Random Variables](#1-random-variables)
  - [1.1 Probability Distribution and Density Functions](#11-probability-distribution-and-density-functions)
    - [Motivation: From Abstract Events to Numbers](#motivation-from-abstract-events-to-numbers)
    - [Cumulative Distribution Function (CDF)](#cumulative-distribution-function-cdf)
    - [Probability Density Function (PDF)](#probability-density-function-pdf)
  - [1.2 Statistical Averages (Moments)](#12-statistical-averages-moments)
    - [Mean (First Moment)](#mean-first-moment)
    - [Moments and Central Moments](#moments-and-central-moments)
    - [Variance and Standard Deviation](#variance-and-standard-deviation)
    - [Higher-Order Descriptors](#higher-order-descriptors)
  - [1.3 Joint Statistical Description of Two Random Variables](#13-joint-statistical-description-of-two-random-variables)
    - [Cross-Correlation and Covariance](#cross-correlation-and-covariance)
    - [Independence vs. Uncorrelated](#independence-vs-uncorrelated)
  - [1.4 Common Random Variable Distributions](#14-common-random-variable-distributions)
    - [Gaussian (Normal) Distribution](#gaussian-normal-distribution)
    - [Uniform Distribution](#uniform-distribution)
    - [Bernoulli Distribution](#bernoulli-distribution)
- [§2 Stochastic Processes and Their Statistical Description](#2-stochastic-processes-and-their-statistical-description)
  - [2.1 Definition of a Stochastic Process](#21-definition-of-a-stochastic-process)
  - [2.2 Ensemble Averages (First- and Second-Order Statistics)](#22-ensemble-averages-first--and-second-order-statistics)
    - [Mean and Variance](#mean-and-variance)
    - [Autocorrelation and Autocovariance](#autocorrelation-and-autocovariance)
    - [Cross-Correlation and Cross-Covariance](#cross-correlation-and-cross-covariance)
    - [Special Process Types Defined by Their Statistics](#special-process-types-defined-by-their-statistics)
  - [2.3 Gaussian Random Sequences](#23-gaussian-random-sequences)
  - [2.4 Stationarity](#24-stationarity)
    - [Strict-Sense Stationarity (SSS)](#strict-sense-stationarity-sss)
    - [Wide-Sense Stationarity (WSS)](#wide-sense-stationarity-wss)
    - [Properties of the WSS Autocorrelation Sequence](#properties-of-the-wss-autocorrelation-sequence)
    - [Why Autocorrelation Is Positive Semidefinite](#why-autocorrelation-is-positive-semidefinite)
    - [From the Quadratic Form to a PSD-Weighted Integral](#from-the-quadratic-form-to-a-psd-weighted-integral)
    - [Why Positive Semidefiniteness Forces the PSD to Be Nonnegative](#why-positive-semidefiniteness-forces-the-psd-to-be-nonnegative)
    - [Symmetry and Nonnegativity Play Different Roles](#symmetry-and-nonnegativity-play-different-roles)
  - [2.5 Power Spectral Density (Wiener–Khinchin Theorem)](#25-power-spectral-density-wienerkhinchin-theorem)
    - [Properties of the PSD](#properties-of-the-psd)
    - [Complex Spectral Density (z-Domain)](#complex-spectral-density-z-domain)
    - [Cross-Power Spectral Density](#cross-power-spectral-density)
    - [Harmonic Processes](#harmonic-processes)
  - [2.6 Correlation Matrices of Stationary Processes](#26-correlation-matrices-of-stationary-processes)
  - [2.7 Ergodicity](#27-ergodicity)
    - [Ensemble Averages vs. Time Averages](#ensemble-averages-vs-time-averages)
    - [Ergodic Processes](#ergodic-processes)
  - [2.8 White Noise](#28-white-noise)
- [§3 Random Processes through Filters](#3-random-processes-through-filters)
  - [3.1 Time-Domain Analysis](#31-time-domain-analysis)
    - [Setup](#setup)
    - [Output Mean](#output-mean)
    - [Input-Output Cross-Correlation](#input-output-cross-correlation)
    - [Output Autocorrelation](#output-autocorrelation)
    - [Output Power (Mean-Square Value)](#output-power-mean-square-value)
  - [3.2 Frequency-Domain Analysis](#32-frequency-domain-analysis)
    - [Output Variance Calculation Example](#output-variance-calculation-example)
- [§4 Spectral Factorization](#4-spectral-factorization)
  - [4.1 The Central Question](#41-the-central-question)
    - [How This Question Follows from the Previous Section](#how-this-question-follows-from-the-previous-section)
    - [Why Require a Minimum-Phase Factor?](#why-require-a-minimum-phase-factor)
  - [4.2 Pole-Zero Structure of the PSD](#42-pole-zero-structure-of-the-psd)
    - [What Does “Even Multiplicity” Mean?](#what-does-even-multiplicity-mean)
  - [4.3 Minimum-Phase Spectral Factor](#43-minimum-phase-spectral-factor)
  - [4.4 Innovations Representation](#44-innovations-representation)
- [§5 Special Types of Random Processes](#5-special-types-of-random-processes)
    - [Why Study AR, MA, and ARMA Models?](#why-study-ar-ma-and-arma-models)
    - [Typical Examples](#typical-examples)
  - [5.1 ARMA (Autoregressive Moving-Average) Processes](#51-arma-autoregressive-moving-average-processes)
    - [Definition](#definition)
    - [Power Spectral Density](#power-spectral-density)
    - [Yule-Walker Equations for ARMA](#yule-walker-equations-for-arma)
  - [5.2 AR (Autoregressive) Processes](#52-ar-autoregressive-processes)
    - [Definition](#definition-1)
    - [Yule-Walker Equations for AR](#yule-walker-equations-for-ar)
    - [Power Spectral Density of AR($p$)](#power-spectral-density-of-arp)
  - [5.3 MA (Moving-Average) Processes](#53-ma-moving-average-processes)
    - [Definition](#definition-2)
    - [Power Spectral Density of MA($q$)](#power-spectral-density-of-maq)
    - [Autocorrelation of MA($q$)](#autocorrelation-of-maq)
    - [Why the MA Representation Is Not Unique](#why-the-ma-representation-is-not-unique)
  - [5.4 Interactive Comparison of AR, MA, and ARMA Spectra](#54-interactive-comparison-of-ar-ma-and-arma-spectra)
  - [5.5 ARMA, AR, MA: Summary and Comparison](#55-arma-ar-ma-summary-and-comparison)
- [§6 Covariance Diagonalization, Whitening, and Orthogonal Transforms](#6-covariance-diagonalization-whitening-and-orthogonal-transforms)
    - [Why Does This Section Belong Here?](#why-does-this-section-belong-here)
    - [Concrete Connection to the AR Models of §5](#concrete-connection-to-the-ar-models-of-5)
  - [6.1 Hilbert Space and Orthogonal Transforms](#61-hilbert-space-and-orthogonal-transforms)
    - [Hierarchy of Vector Spaces](#hierarchy-of-vector-spaces)
    - [Orthogonal Transforms in Finite Dimensions](#orthogonal-transforms-in-finite-dimensions)
    - [Advantages of Orthogonal Transforms](#advantages-of-orthogonal-transforms)
  - [6.2 KL Transform (Karhunen-Loève Transform)](#62-kl-transform-karhunen-loève-transform)
    - [Motivation](#motivation)
    - [Derivation: Diagonalizing the Covariance Matrix via Eigendecomposition](#derivation-diagonalizing-the-covariance-matrix-via-eigendecomposition)
    - [Optimal Reduced-Basis Representation (PCA)](#optimal-reduced-basis-representation-pca)
    - [Properties of the KL Transform (Advantages and Disadvantages)](#properties-of-the-kl-transform-advantages-and-disadvantages)
    - [Isotropic (Whitening) Transformation](#isotropic-whitening-transformation)
  - [6.3 Discrete Cosine Transform (DCT)](#63-discrete-cosine-transform-dct)
    - [Motivation](#motivation-1)
    - [DCT-II Definition](#dct-ii-definition)
    - [Four Variants of DCT](#four-variants-of-dct)
    - [Advantages over KL Transform](#advantages-over-kl-transform)
    - [Where These Ideas Reappear](#where-these-ideas-reappear)
- [§7 Basic Parametric Estimation Methods](#7-basic-parametric-estimation-methods)
  - [7.1 Performance of Estimators](#71-performance-of-estimators)
    - [The Estimation Problem](#the-estimation-problem)
    - [Bias](#bias)
    - [Variance and MSE](#variance-and-mse)
    - [Cramér-Rao Lower Bound (CRLB)](#cramér-rao-lower-bound-crlb)
    - [Consistency](#consistency)
  - [7.2 Sample Estimates of Random Signal Statistics (Method of Moments)](#72-sample-estimates-of-random-signal-statistics-method-of-moments)
    - [Sample Mean](#sample-mean)
    - [Sample Autocorrelation — Biased Estimate](#sample-autocorrelation--biased-estimate)
    - [Sample Autocorrelation — Unbiased Estimate](#sample-autocorrelation--unbiased-estimate)
  - [7.3 Least-Squares (LS) Estimation](#73-least-squares-ls-estimation)
    - [Problem Setup](#problem-setup)
    - [Normal Equations and LS Solution](#normal-equations-and-ls-solution)
    - [Properties of the LS Estimate](#properties-of-the-ls-estimate)
    - [Weighted Least Squares (WLS)](#weighted-least-squares-wls)
  - [7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation](#74-linear-minimum-mean-square-error-lmmse-estimation)
    - [Orthogonality Principle](#orthogonality-principle)
  - [7.5 Maximum Likelihood (ML) Estimation](#75-maximum-likelihood-ml-estimation)
    - [Definition](#definition-3)
    - [Properties of ML Estimates](#properties-of-ml-estimates)
    - [Example: ML Estimation of the Mean of a Gaussian Process](#example-ml-estimation-of-the-mean-of-a-gaussian-process)
    - [Application: Time-Delay Estimation via Generalized Cross-Correlation (GCC)](#application-time-delay-estimation-via-generalized-cross-correlation-gcc)
  - [7.6 Bayesian Estimation (Introduction)](#76-bayesian-estimation-introduction)
  - [Chapter 2 Summary](#chapter-2-summary)
    - [Looking Ahead](#looking-ahead)

---

## Notation and Variable Definitions

All symbols used in this chapter are listed below. Where a symbol carries different meanings in different sections, the context is explicitly noted.

### Probability and Statistics

| Symbol | Definition |
|--------|-----------|
| $S = \lbrace \zeta_1, \zeta_2, \ldots\rbrace$ | Sample space (universal set of all outcomes) |
| $\zeta$ | A random outcome (element of the abstract probability space) |
| $x(\zeta)$ | Random variable: a mapping from outcome $\zeta$ to a real number $x$ |
| $F_x(x) \triangleq \Pr\lbrace x(\zeta) \le x\rbrace$ | Cumulative distribution function (CDF) |
| $f_x(x) = dF_x(x)/dx$ | Probability density function (PDF) |
| $p_k = \Pr\lbrace x(\zeta) = x_k\rbrace$ | Probability mass function (PMF), for discrete-valued RVs |
| $\mu_x = E\lbrace x(\zeta)\rbrace$ | Mean (first moment) of the random variable $x(\zeta)$ |
| $\sigma_x^2 = E\lbrace \lvert x - \mu_x\rvert^2\rbrace$ | Variance (second central moment) |
| $\sigma_x$ | Standard deviation |
| $r_x^{(m)} = E\lbrace x^m(\zeta)\rbrace$ | $m$-th order moment |
| $\gamma_x^{(m)} = E\lbrace (x-\mu_x)^m\rbrace$ | $m$-th order central moment |
| $\tilde{\kappa}_x^{(3)}$ | Skewness (normalized 3rd central moment) |
| $\tilde{\kappa}_x^{(4)}$ | Kurtosis (normalized 4th central moment $-3$) |
| $\Phi_x(\xi) = E\lbrace e^{j\xi x(\zeta)}\rbrace$ | Characteristic function |

### Random Vectors

| Symbol | Definition |
|--------|-----------|
| $\mathbf{x}(\zeta) = [x_1(\zeta),\ldots,x_M(\zeta)]^T$ | Random vector of dimension $M$ |
| $\boldsymbol{\mu}_x = E\lbrace \mathbf{x}\rbrace$ | Mean vector |
| $\mathbf{R}_x = E\lbrace \mathbf{x}\mathbf{x}^H\rbrace$ | Correlation matrix ($M\times M$, Hermitian non-negative definite) |
| $\boldsymbol{\Sigma}_x = E\lbrace (\mathbf{x}-\boldsymbol{\mu}_x)(\mathbf{x}-\boldsymbol{\mu}_x)^H\rbrace$ | Covariance matrix |
| $r_{x_i x_j} = E\lbrace x_i x_j^{\ast}\rbrace$ | Cross-correlation between $x_i$ and $x_j$ |
| $\gamma_{x_i x_j}$ | Cross-covariance between $x_i$ and $x_j$ |
| $\rho_{x_i x_j} = \gamma_{x_i x_j}/(\sigma_{x_i}\sigma_{x_j})$ | Correlation coefficient, $\lvert\rho\rvert\le 1$ |

### Random Processes (Sequences)

| Symbol | Definition |
|--------|-----------|
| $x(n) \equiv x(n,\zeta)$ | Discrete-time stochastic process (random sequence) |
| $\mu_x(n) = E\lbrace x(n)\rbrace$ | Mean function (may be time-varying) |
| $\sigma_x^2(n) = E\lbrace \lvert x(n)-\mu_x(n)\rvert^2\rbrace$ | Variance function |
| $r_{xx}(n_1, n_2) = E\lbrace x(n_1)x^{\ast}(n_2)\rbrace$ | Autocorrelation function |
| $\gamma_{xx}(n_1, n_2)$ | Autocovariance function |
| $r_{xy}(n_1, n_2) = E\lbrace x(n_1)y^{\ast}(n_2)\rbrace$ | Cross-correlation function |
| $\gamma_{xy}(n_1, n_2)$ | Cross-covariance function |
| $\rho_{xy}(n_1,n_2)$ | Normalized cross-correlation coefficient |
| $r_x(l) = E\lbrace x(n+l)x^{\ast}(n)\rbrace$ | WSS autocorrelation (function of lag $l$ only) |
| $\gamma_x(l) = r_x(l) - \lvert\mu_x\rvert^2$ | WSS autocovariance |
| $r_{xy}(l) = E\lbrace x(n)y^{\ast}(n-l)\rbrace$ | WSS cross-correlation |

### Power Spectral Density and z-Domain

| Symbol | Definition |
|--------|-----------|
| $R_x(e^{j\omega}) = \sum_{l=-\infty}^{\infty} r_x(l)e^{-j\omega l}$ | Power spectral density (PSD, or autoPSD) |
| $R_x(z) = \sum_{l=-\infty}^{\infty} r_x(l) z^{-l}$ | Complex spectral density (z-transform of $r_x(l)$) |
| $R_{xy}(e^{j\omega})$ | Cross-power spectral density |
| $G_{xy}(e^{j\omega})$ | Coherence function |
| $\lvert G_{xy}(e^{j\omega})\rvert^2$ | Magnitude-squared coherence (MSC) |
| $\sigma_w^2$ | Variance of white noise process |
| $w(n) \sim \mathrm{WN}(\mu_w, \sigma_w^2)$ | White noise with mean $\mu_w$, variance $\sigma_w^2$ |
| $w(n) \sim \mathrm{WGN}(\mu_w, \sigma_w^2)$ | White Gaussian noise |
| $w(n) \sim \mathrm{IID}(\mu_w, \sigma_w^2)$ | Independently and identically distributed (strict white noise) |

### Correlation Matrices

| Symbol | Definition |
|--------|-----------|
| $\mathbf{R}_x$ | Autocorrelation matrix of stationary $x(n)$: Hermitian, Toeplitz, non-negative definite |
| $\mathbf{Q}_x = [\mathbf{q}_1, \mathbf{q}_2, \ldots, \mathbf{q}_M]$ | Eigenmatrix (unitary, columns are eigenvectors of $\mathbf{R}_x$) |
| $\boldsymbol{\Lambda}_x = \mathrm{diag}\lbrace \lambda_1, \ldots, \lambda_M\rbrace$ | Diagonal matrix of eigenvalues, $\lambda_i \ge 0$ |
| $\mathbf{R}_x = \mathbf{Q}_x \boldsymbol{\Lambda}_x \mathbf{Q}_x^H$ | Eigendecomposition of the correlation matrix |
| $\mathbf{L}$ | Unit lower triangular matrix in LDL$^H$ decomposition |
| $\mathbf{D}_L = \mathrm{diag}\lbrace \xi_1,\ldots,\xi_M\rbrace$ | Diagonal matrix with positive elements (LDL$^H$ decomposition) |

### Linear Signal Models

| Symbol | Definition |
|--------|-----------|
| $a_k$, $k=1,\ldots,p$ | AR (autoregressive) coefficients |
| $b_k$, $k=0,\ldots,q$ | MA (moving-average) coefficients |
| $H(z)$ | Transfer function of the signal model filter |
| $\sigma_w^2$ | Driving white-noise variance (model excitation power) |
| $P_x(z) = \sigma_w^2 H(z)H^{\ast}(1/z^{\ast})$ | Complex power spectral density (rational spectral density) |
| $H_+(z)$ | Minimum-phase spectral factor of $P_x(z)$ |

### Estimation Theory

| Symbol | Definition |
|--------|-----------|
| $\hat{\theta}$ | Estimate of the deterministic parameter $\theta$ |
| $b(\hat{\theta}) = E\lbrace \hat{\theta}\rbrace - \theta$ | Bias of the estimator |
| $\mathrm{MSE}(\hat{\theta}) = E\lbrace \lvert\hat{\theta}-\theta\rvert^2\rbrace$ | Mean-squared error |
| $\mathrm{CRLB}$ | Cramér–Rao lower bound on the estimator variance |
| $\mathbf{J}(\boldsymbol{\theta})$ | Fisher information matrix |
| $\mathbf{A}^T, \mathbf{A}^H$ | Transpose and Hermitian (conjugate) transpose |
| $\hat{\boldsymbol{\theta}}_{\mathrm{LS}}$ | Least-squares estimate |
| $\hat{\boldsymbol{\theta}}_{\mathrm{ML}}$ | Maximum-likelihood estimate |
| $\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}$ | Maximum a posteriori estimate |
| $\hat{\boldsymbol{\theta}}_{\mathrm{MMSE}}$ | Minimum mean-square-error estimate |

---

# §1 Random Variables

> 📖 Textbook §3.1 (Random Variables)

---

### Guiding Question

An active sonar examines one matched-filter output from a range–bearing cell after transmitting a ping. When an underwater target is present, engineers model its echo as a deterministic normalized level $s=2$; ambient ocean noise and receiver self-noise are modeled together as $w\sim\mathcal{N}(0,1)$, so the measured output is $x=s+w$. The sonar declares a contact when $x>3$. Under this target-present model, calculate the detection percentage, the mean, and the variance of $x$. A second hydrophone channel measures $y=s+v$, with $v\sim\mathcal{N}(0,1)$ and $E\lbrace wv\rbrace =0.6$ because both hydrophones sense part of the same ambient noise field. Calculate the covariance and correlation coefficient between $x$ and $y$, and decide whether the two outputs may be treated as independent.

Before this section, the words “Gaussian,” “variance,” and “independent” have not yet been turned into computational tools. By the end of §1, we will be able to answer every part—and explain why zero covariance alone is usually not enough to establish independence.

---

**§1 Random Variables**

- [1.1 Probability Distribution and Density Functions](#11-probability-distribution-and-density-functions)
- <a href="#12-statistical-averages-moments" style="color: #a0a0a0;">1.2 Statistical Averages (Moments)</a>
- <a href="#13-joint-statistical-description-of-two-random-variables" style="color: #a0a0a0;">1.3 Joint Statistical Description of Two Random Variables</a>
- <a href="#14-common-random-variable-distributions" style="color: #a0a0a0;">1.4 Common Random Variable Distributions</a>

---

## 1.1 Probability Distribution and Density Functions

### Motivation: From Abstract Events to Numbers

In engineering, we must handle random phenomena — the amplitude of acoustic noise, the path delay of a radar return, the channel coefficient in a wireless link — in a quantitative way. The theory of probability begins with an abstract probability space $(S, \mathcal{F}, \Pr)$, where $S$ is the sample space of all possible outcomes $\zeta$. This abstraction is difficult to manipulate with calculus. A **random variable** solves this problem by mapping each abstract outcome to a number on the real line.

> **Definition 2.1 (Random Variable).** A *random variable* $x(\zeta)$ is a function that assigns a real number $x$ to every outcome $\zeta \in S$, satisfying: (1) the set $\lbrace x(\zeta) \le x\rbrace$ is an event in $S$ for every $x$; (2) $\Pr\lbrace x(\zeta)=\pm\infty\rbrace=0$.

> ![Figure 1.1](./CourseADSP2026/Fig/Chapter_2/fig_1_1.png)
>
> *Figure 1.1 (Textbook Fig. 3.1, p. 76): Graphical illustration of the random variable mapping — the abstract sample space $S$ on the left is mapped to the real line $\mathbb{R}$ on the right. Each outcome $\zeta_k$ (an abstract event) gets assigned a numerical value $x(\zeta_k)$.*

**Key insight:** once outcomes are mapped to numbers, we can apply integration and differentiation — the standard tools of analysis — to compute probabilities and expectations.

### Cumulative Distribution Function (CDF)

$$\boxed{F_x(x) \triangleq \Pr\lbrace x(\zeta) \le x\rbrace}$$

Properties of any valid CDF:
- $0 \le F_x(x) \le 1$
- $F_x(-\infty) = 0$, $F_x(+\infty) = 1$
- Monotonically non-decreasing and right-continuous

### Probability Density Function (PDF)

For continuous-valued random variables, the **PDF** is the formal derivative of the CDF:

$$\boxed{f_x(x) \triangleq \frac{dF_x(x)}{dx}}$$

The PDF is **not** a probability by itself; to get a probability, you must integrate it over an interval:

$$\Pr\lbrace x_1 < x(\zeta) \le x_2\rbrace = F_x(x_2) - F_x(x_1) = \int_{x_1}^{x_2} f_x(x)\, dx$$

Any valid PDF satisfies:
$$f_x(x) \ge 0 \quad \text{and} \quad \int_{-\infty}^{+\infty} f_x(x)\, dx = 1$$

For **discrete-valued** random variables, the **probability mass function (PMF)** $p_k = \Pr\lbrace x(\zeta) = x_k\rbrace$ replaces the PDF. We can unify both cases by allowing impulses in the PDF: $f_x(x) = \sum_k p_k \delta(x - x_k)$.

---

**§1 Random Variables**

- <a href="#11-probability-distribution-and-density-functions" style="color: #a0a0a0;">1.1 Probability Distribution and Density Functions</a>
- [1.2 Statistical Averages (Moments)](#12-statistical-averages-moments)
- <a href="#13-joint-statistical-description-of-two-random-variables" style="color: #a0a0a0;">1.3 Joint Statistical Description of Two Random Variables</a>
- <a href="#14-common-random-variable-distributions" style="color: #a0a0a0;">1.4 Common Random Variable Distributions</a>

---

## 1.2 Statistical Averages (Moments)

Rather than specifying the entire PDF, it is often sufficient to summarize a random variable by a few numerical descriptors — its **moments**. These are computed via the **expectation operator** $E\lbrace \cdot\rbrace$.

### Mean (First Moment)

$$\boxed{\mu_x = E\lbrace x(\zeta)\rbrace = \int_{-\infty}^{+\infty} x\, f_x(x)\, dx}$$

The mean $\mu_x$ is the "center of gravity" of the density function $f_x(x)$ — the location around which the random variable tends to cluster.

**Key property (linearity):** $E\lbrace \alpha x(\zeta) + \beta\rbrace = \alpha \mu_x + \beta$.

### Moments and Central Moments

The **$m$-th moment** is $r_x^{(m)} = E\lbrace x^m(\zeta)\rbrace$. In particular:
- $r_x^{(0)} = 1$ (normalization)
- $r_x^{(1)} = \mu_x$ (mean)
- $r_x^{(2)} = E\lbrace x^2\rbrace$ (**mean-square value** — total average power if $x$ is a signal)

The **$m$-th central moment** measures spread around the mean: $\gamma_x^{(m)} = E\lbrace (x - \mu_x)^m\rbrace$. The relationship between moments and central moments is:

$$\gamma_x^{(m)} = \sum_{k=0}^{m} \binom{m}{k} (-1)^k \mu_x^k\, r_x^{(m-k)}$$

### Variance and Standard Deviation

$$\boxed{\sigma_x^2 \triangleq \gamma_x^{(2)} = E\lbrace \lvert x(\zeta) - \mu_x\rvert^2\rbrace = E\lbrace x^2\rbrace - \mu_x^2}$$

The variance $\sigma_x^2$ measures the **spread** of the distribution around the mean. The **standard deviation** $\sigma_x = \sqrt{\sigma_x^2}$ has the same physical units as $x(\zeta)$.

> **Physical meaning:** $\sigma_x^2$ is the AC power of the random variable (the DC component having been removed), while $r_x^{(2)} = E\lbrace x^2\rbrace$ is the total average power:
>
> $$\underbrace{E\lbrace x^2\rbrace}_{\text{total power}} = \underbrace{\mu_x^2}_{\text{DC power}} + \underbrace{\sigma_x^2}_{\text{AC power}}$$

### Higher-Order Descriptors

> ![Figure 1.2](./CourseADSP2026/Fig/Chapter_2/fig_1_2.png)
>
> *Figure 1.2 (Textbook Fig. 3.2, p. 78): Illustration of mean, variance, skewness, and kurtosis for two different distributions. (a) Mean: the "balance point" of the density. (b) Variance: the spread. (c) Skewness: the asymmetry around the mean. (d) Kurtosis: the relative peakedness compared to a Gaussian.*

**Skewness** characterizes the asymmetry of the distribution:

$$\tilde{\kappa}_x^{(3)} \triangleq \frac{\gamma_x^{(3)}}{\sigma_x^3} = E\!\left\lbrace \left(\frac{x - \mu_x}{\sigma_x}\right)^3\right\rbrace$$

- $\tilde{\kappa}_x^{(3)} = 0$: symmetric distribution
- $\tilde{\kappa}_x^{(3)} > 0$: right-tailed (leans to the right)
- $\tilde{\kappa}_x^{(3)} < 0$: left-tailed

**Kurtosis** characterizes the peakedness relative to a Gaussian distribution:

$$\tilde{\kappa}_x^{(4)} \triangleq \frac{\gamma_x^{(4)}}{\sigma_x^4} - 3$$

The $-3$ normalization makes the kurtosis zero for a Gaussian. Distributions with $\tilde{\kappa}_x^{(4)} > 0$ (leptokurtic) have heavier tails than Gaussian — they produce more "outliers." This matters greatly for radar, sonar, and communication channel models.

**Chebyshev's Inequality:** A universal (distribution-free) bound on how far a random variable can stray from its mean:

$$\Pr\lbrace \lvert x(\zeta) - \mu_x\rvert \ge k\sigma_x\rbrace \le \frac{1}{k^2}, \qquad k > 0$$

---

**§1 Random Variables**

- <a href="#11-probability-distribution-and-density-functions" style="color: #a0a0a0;">1.1 Probability Distribution and Density Functions</a>
- <a href="#12-statistical-averages-moments" style="color: #a0a0a0;">1.2 Statistical Averages (Moments)</a>
- [1.3 Joint Statistical Description of Two Random Variables](#13-joint-statistical-description-of-two-random-variables)
- <a href="#14-common-random-variable-distributions" style="color: #a0a0a0;">1.4 Common Random Variable Distributions</a>

---

## 1.3 Joint Statistical Description of Two Random Variables

When two random variables $x_1(\zeta)$ and $x_2(\zeta)$ are defined on the same probability space, they are jointly described by the **joint PDF** $f_{x_1 x_2}(x_1, x_2)$. The individual (marginal) PDFs are recovered by integration:

$$f_{x_1}(x_1) = \int_{-\infty}^{+\infty} f_{x_1 x_2}(x_1, x_2)\, dx_2$$

### Cross-Correlation and Covariance

The **cross-correlation** between $x_1(\zeta)$ and $x_2(\zeta)$:

$$r_{x_1 x_2} = E\lbrace x_1(\zeta)\, x_2^{\ast}(\zeta)\rbrace = \int\!\!\int x_1 x_2^{\ast}\, f_{x_1 x_2}(x_1, x_2)\, dx_1\, dx_2$$

The **cross-covariance** (centered version):

$$\gamma_{x_1 x_2} = E\lbrace (x_1 - \mu_{x_1})(x_2 - \mu_{x_2})^{\ast}\rbrace = r_{x_1 x_2} - \mu_{x_1}\mu_{x_2}^{\ast}$$

The **correlation coefficient** (normalized to $[-1, 1]$):

$$\rho_{x_1 x_2} = \frac{\gamma_{x_1 x_2}}{\sigma_{x_1} \sigma_{x_2}}, \qquad \lvert\rho_{x_1 x_2}\rvert \le 1$$

$\lvert\rho\rvert = 1$ indicates a perfect linear relationship; $\lvert\rho\rvert = 0$ indicates **uncorrelated** variables.

> **Proof that $\lvert\rho\rvert \le 1$ (Cauchy-Schwarz inequality).** The Cauchy-Schwarz inequality for expectations states that for any two random variables $U$ and $V$:
>
> $$\lvert E\lbrace UV\rbrace \rvert^2 \le E\lbrace \lvert U\rvert^2\rbrace  \cdot E\lbrace \lvert V\rvert^2\rbrace $$
>
> Set $U = x_1 - \mu_{x_1}$ and $V = x_2 - \mu_{x_2}$. Then $E\lbrace UV\rbrace  = \gamma_{x_1 x_2}$, $E\lbrace \lvert U\rvert^2\rbrace  = \sigma_{x_1}^2$, and $E\lbrace \lvert V\rvert^2\rbrace  = \sigma_{x_2}^2$. Substituting:
>
> $$\lvert\gamma_{x_1 x_2}\rvert^2 \le \sigma_{x_1}^2 \cdot \sigma_{x_2}^2$$
>
> Dividing both sides by $\sigma_{x_1}^2 \sigma_{x_2}^2$ and taking the square root:
>
> $$\lvert\rho_{x_1 x_2}\rvert = \frac{\lvert\gamma_{x_1 x_2}\rvert}{\sigma_{x_1}\sigma_{x_2}} \le 1$$
>
> **Equality conditions:** Equality holds if and only if $U = cV$ for some constant $c$, i.e., $x_1 - \mu_{x_1} = c(x_2 - \mu_{x_2})$ (a perfect linear relationship). If $c > 0$, then $\rho = +1$; if $c < 0$, then $\rho = -1$.

### Independence vs. Uncorrelated

Two random variables are:
- **Statistically independent** if $f_{x_1 x_2}(x_1, x_2) = f_{x_1}(x_1) f_{x_2}(x_2)$ — the full joint density factors.
- **Uncorrelated** if $\gamma_{x_1 x_2} = 0$, equivalently $r_{x_1 x_2} = \mu_{x_1}\mu_{x_2}^{\ast}$ — only the second-order moment factors.

> **Important distinction:** Independence implies uncorrelated. The converse is **not** true in general — uncorrelated random variables can still be statistically dependent through higher-order moments. The **only exception** is the Gaussian distribution: for jointly Gaussian random variables, uncorrelated implies independence.

---

**§1 Random Variables**

- <a href="#11-probability-distribution-and-density-functions" style="color: #a0a0a0;">1.1 Probability Distribution and Density Functions</a>
- <a href="#12-statistical-averages-moments" style="color: #a0a0a0;">1.2 Statistical Averages (Moments)</a>
- <a href="#13-joint-statistical-description-of-two-random-variables" style="color: #a0a0a0;">1.3 Joint Statistical Description of Two Random Variables</a>
- [1.4 Common Random Variable Distributions](#14-common-random-variable-distributions)

---

## 1.4 Common Random Variable Distributions

> ![Figure 1.3](./CourseADSP2026/Fig/Chapter_2/fig_1_3.png)
>
> *Figure 1.3 (Textbook Fig. 3.3, p. 81): PDF plots of three common distributions — Uniform (flat top, bounded support), Gaussian (bell-shaped, infinite support), and Bernoulli/Exponential. The Gaussian plays a central role because of the Central Limit Theorem.*

### Gaussian (Normal) Distribution

$$\boxed{f_x(x) = \frac{1}{\sqrt{2\pi}\,\sigma_x}\exp\!\left(-\frac{(x-\mu_x)^2}{2\sigma_x^2}\right), \qquad -\infty < x < +\infty}$$

Notation: $x(\zeta) \sim \mathcal{N}(\mu_x, \sigma_x^2)$.

The Gaussian distribution is uniquely characterized by just two parameters $(\mu_x, \sigma_x^2)$ — all higher-order cumulants are zero. This makes Gaussian processes analytically tractable and is why they appear so frequently in statistical signal processing.

**Why Gaussian is ubiquitous — the Central Limit Theorem (CLT):** If $x_1, x_2, \ldots, x_N$ are IID random variables with mean $\mu$ and finite variance $\sigma^2$, then the normalized sum

$$\frac{1}{\sqrt{N}}\sum_{k=1}^{N}(x_k - \mu) \xrightarrow{\mathcal{D}} \mathcal{N}(0, \sigma^2) \quad \text{as } N \to \infty$$

converges in distribution to a Gaussian. In practice, thermal noise is the superposition of countless independent electron-hole pair events — by the CLT, the aggregate is Gaussian to an excellent approximation.

### Uniform Distribution

$$f_x(x) = \frac{1}{b-a}, \quad a \le x \le b; \qquad f_x(x) = 0 \text{ otherwise}$$

Mean $\mu_x = (a+b)/2$; Variance $\sigma_x^2 = (b-a)^2/12$.

Used to model phase angles (uniformly on $[0, 2\pi]$) and to generate other distributions via the **inverse-transform method**: if $U \sim \text{Uniform}[0,1]$, then $x = F_x^{-1}(U)$ has CDF $F_x$.

The phase-angle example means that all angles in one full cycle are equally likely: no direction on the unit circle is preferred, so the probability of falling in an interval is proportional only to the interval length. For example, for $\Theta \sim \text{Uniform}[0,2\pi]$,

$$\Pr\lbrace  \alpha \le \Theta \le \beta \rbrace  = \frac{\beta-\alpha}{2\pi}, \qquad 0 \le \alpha \le \beta \le 2\pi.$$

The inverse-transform method is a standard way to turn a uniform random number generator into samples from any desired distribution. Since the CDF $F_x(t)$ maps a value $t$ to a probability level in $[0,1]$, its inverse maps a probability level $U$ back to the corresponding value of $x$. Therefore,

$$\Pr\lbrace F_x^{-1}(U) \le t\rbrace  = \Pr\lbrace U \le F_x(t)\rbrace  = F_x(t),$$

so $F_x^{-1}(U)$ indeed has CDF $F_x$. In simulations, this is why uniform random variables are often treated as the basic source of randomness.

**Worked example — generating an exponential distribution.** Suppose we only have a generator for $U \sim \text{Uniform}[0,1]$ but want samples from an exponential distribution with rate $\lambda$, whose CDF is

$$F_x(t) = 1 - e^{-\lambda t}, \qquad t \ge 0.$$

Setting $U = F_x(t)$ and solving for $t$ gives the inverse function:

$$U = 1 - e^{-\lambda t} \;\Longrightarrow\; e^{-\lambda t} = 1 - U \;\Longrightarrow\; F_x^{-1}(U) = -\frac{1}{\lambda}\ln(1 - U).$$

Substituting into the identity above verifies the result:

$$\Pr\lbrace F_x^{-1}(U) \le t\rbrace  = \Pr\lbrace U \le F_x(t)\rbrace  = 1 - e^{-\lambda t},$$

which is exactly the exponential CDF, so $x = -\frac{1}{\lambda}\ln(1-U)$ is exponentially distributed. Intuitively, the CDF compresses the $x$-axis onto the probability scale $[0,1]$; the inverse runs this backward, stretching regions of high density (where $F_x$ rises steeply) so that more uniform samples land there. Since $1-U$ and $U$ are identically distributed, one often writes simply $x = -\ln(U)/\lambda$ in code.

### Bernoulli Distribution

A discrete-valued distribution with $p_1 = \Pr\lbrace x = +1\rbrace = 1/2$, $p_2 = \Pr\lbrace x = -1\rbrace = 1/2$. Models binary random variables such as coin-flip outcomes. Used as the excitation for Bernoulli white noise.

---

### Answer to the Guiding Question

**Question.** An active sonar examines one matched-filter output from a range–bearing cell after transmitting a ping. When an underwater target is present, engineers model its echo as a deterministic normalized level $s=2$; ambient ocean noise and receiver self-noise are modeled together as $w\sim\mathcal{N}(0,1)$, so the measured output is $x=s+w$. The sonar declares a contact when $x>3$. Under this target-present model, calculate the detection percentage, the mean, and the variance of $x$. A second hydrophone channel measures $y=s+v$, with $v\sim\mathcal{N}(0,1)$ and $E\lbrace wv\rbrace =0.6$ because both hydrophones sense part of the same ambient noise field. Calculate the covariance and correlation coefficient between $x$ and $y$, and decide whether the two outputs may be treated as independent.

**Answer.**

Since $x=2+w$ and $w\sim\mathcal{N}(0,1)$, translation of a Gaussian random variable gives

$$x\sim\mathcal{N}(2,1).$$

The decision event $x>3$ is equivalent to $w>1$. If $\Phi(a)$ denotes the standard-normal CDF,

$$P_D=\Pr\lbrace x>3\rbrace =\Pr\lbrace w>1\rbrace =1-\Phi(1)\approx 0.1587.$$

Linearity of expectation gives $E\lbrace x\rbrace =2+E\lbrace w\rbrace =2$, and adding a constant does not change variance, so $\operatorname{var}(x)=\operatorname{var}(w)=1$.

For the two hydrophone channels,

$$\operatorname{cov}(x,y)=E\lbrace (x-2)(y-2)\rbrace =E\lbrace wv\rbrace =0.6.$$

Because $\sigma_x=\sigma_y=1$, their correlation coefficient is

$$\rho_{xy}=\frac{\operatorname{cov}(x,y)}{\sigma_x\sigma_y}=0.6.$$

Therefore $x$ and $y$ are correlated and cannot be independent: independence would imply zero covariance. More generally, the converse is false—zero covariance does not normally imply independence. It would imply independence only with an additional condition such as joint Gaussianity. **Numerically, the detection rate is $15.87\%$, $E\lbrace x\rbrace =2$, $\operatorname{var}(x)=1$, $\operatorname{cov}(x,y)=0.6$, and $\rho_{xy}=0.6$.**

---

# §2 Stochastic Processes and Their Statistical Description

> 📖 Textbook §3.3 (Discrete-Time Stochastic Processes, §3.3.1–§3.3.6)

---

### Guiding Question

A passive-sonar buoy monitors the radiated sound of a vessel with a rotating propeller. The blade-rate tone has normalized amplitude $2$ and frequency $\omega_0=\pi/4$ rad/sample; because recording begins at an arbitrary propeller angle, its initial phase $\Theta$ is uniform on $[0,2\pi)$. The hydrophone also records zero-mean white background noise $w(n)$ of variance $1$, independent of the propeller phase. The acoustic record is

$$x(n)=2\cos\!\left(\frac{\pi}{4}n+\Theta\right)+w(n).$$

Is the received sound WSS? Calculate its mean, total power $r_x(0)$, lag-one autocorrelation $r_x(1)$, white spectral-floor level, and the locations and weights of its two spectral lines. For one very long pass-by recording, give the numerical time-average mean, power, and lag-one product expected under ergodicity.

A random-variable description at one time instant cannot answer these questions: we need an ensemble indexed by time, stationarity, correlation sequences, spectra, and ergodicity.

---

**§2 Stochastic Processes and Their Statistical Description**

- [2.1 Definition of a Stochastic Process](#21-definition-of-a-stochastic-process)
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.1 Definition of a Stochastic Process

A **discrete-time stochastic process** (or random sequence) is a family of random variables indexed by the discrete time $n$:

> **Definition 2.2 (Random Sequence).** A function $x(n, \zeta)$, $n \in \mathbb{Z}$, is a random sequence if, for any fixed time $n_0$, the quantity $x(n_0, \zeta)$ is a random variable.

The complete collection of all possible sequences $\lbrace x(n, \zeta)\rbrace$ for all $\zeta \in S$ is called the **ensemble**. Each individual sequence $x(n, \zeta_k)$ for a specific $\zeta_k$ is one **realization** (or sample function) of the process.

> ![Figure 2.1](./CourseADSP2026/Fig/Chapter_2/fig_2_1.png)
>
> *Figure 2.1 (Textbook Fig. 3.7, p. 98): Graphical description of a random sequence. The abstract sample space $S$ (left) maps to an ensemble of deterministic sequences (right). Each row is one realization $x(n, \zeta_k)$ that could be observed in practice. At a fixed time $n_0$ (vertical slice), we have a random variable $x(n_0, \zeta)$.*

There are four possible interpretations of $x(n, \zeta)$, depending on whether $n$ and $\zeta$ are fixed or variable:

| $n$ | $\zeta$ | Interpretation |
|-----|---------|---------------|
| Fixed $n_0$ | Variable | **Random variable** $x(n_0, \zeta)$ at a snapshot in time |
| Variable | Fixed $\zeta_k$ | **Sample sequence** (single deterministic realization) |
| Both fixed | — | A single **number** $x(n_0, \zeta_k)$ |
| Both variable | — | The **stochastic process** itself |

**Compact notation:** We drop $\zeta$ and simply write $x(n)$ to denote either the process or a single realization, with meaning clear from context.

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- [2.2 Ensemble Averages (First- and Second-Order Statistics)](#22-ensemble-averages-first--and-second-order-statistics)
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.2 Ensemble Averages (First- and Second-Order Statistics)

**Ensemble averages** are defined by freezing time and averaging over all realizations:

### Mean and Variance

$$\mu_x(n) = E\lbrace x(n)\rbrace = \int_{-\infty}^{+\infty} x\, f_x(x; n)\, dx$$

$$\sigma_x^2(n) = E\lbrace \lvert x(n) - \mu_x(n)\rvert^2\rbrace = E\lbrace \lvert x(n)\rvert^2\rbrace - \lvert\mu_x(n)\rvert^2$$

Both $\mu_x(n)$ and $\sigma_x^2(n)$ are, in general, functions of time $n$.

### Autocorrelation and Autocovariance

$$\boxed{r_{xx}(n_1, n_2) = E\lbrace x(n_1)\, x^{\ast}(n_2)\rbrace}$$

$$\gamma_{xx}(n_1, n_2) = E\lbrace [x(n_1)-\mu_x(n_1)][x(n_2)-\mu_x(n_2)]^{\ast}\rbrace = r_{xx}(n_1, n_2) - \mu_x(n_1)\mu_x^{\ast}(n_2)$$

The autocorrelation $r_{xx}(n_1, n_2)$ is a function on a **two-dimensional** grid of time indices.

### Cross-Correlation and Cross-Covariance

For two processes $x(n)$ and $y(n)$ defined on the same probability space:

$$r_{xy}(n_1, n_2) = E\lbrace x(n_1)\, y^{\ast}(n_2)\rbrace$$

$$\gamma_{xy}(n_1, n_2) = E\lbrace [x(n_1) - \mu_x(n_1)][y(n_2) - \mu_y(n_2)]^{\ast}\rbrace$$

$$\rho_{xy}(n_1, n_2) = \frac{\gamma_{xy}(n_1, n_2)}{\sigma_x(n_1)\sigma_y(n_2)} \quad \text{(normalized, } \lvert\rho\rvert\le 1\text{)}$$

### Special Process Types Defined by Their Statistics

| Type | Definition | Key Equation |
|------|-----------|-------------|
| **Independent** | All sample values are mutually independent | $f_x(x_1,\ldots,x_k; n_1,\ldots,n_k) = \prod_i f_i(x_i; n_i)$ |
| **Uncorrelated** | Zero cross-covariance for $n_1 \ne n_2$ | $\gamma_x(n_1, n_2) = \sigma_x^2(n_1)\delta(n_1-n_2)$ |
| **Orthogonal** | Zero cross-correlation for $n_1 \ne n_2$ | $r_x(n_1, n_2) = E\lbrace \lvert x(n_1)\rvert^2\rbrace\delta(n_1-n_2)$ |
| **Gaussian** | All finite-order joint distributions are Gaussian | Fully characterized by mean and correlation |

> **Relationship between the types:** Independent $\Rightarrow$ uncorrelated $\Rightarrow$ orthogonal (for zero-mean processes). The converses do not hold in general, but for **Gaussian** processes, uncorrelated $\Leftrightarrow$ independent.

> **Why "orthogonal" is introduced here and not at the random-variable level (§1.3).** The three notions differ only in how the mean is treated:
>
> $$r_{x}(n_1,n_2) = \underbrace{\gamma_x(n_1,n_2)}_{\text{covariance}} + \mu_x(n_1)\mu_x^{\ast}(n_2)$$
>
> - **Uncorrelated:** $\gamma_x(n_1,n_2)=0 \Rightarrow r_x(n_1,n_2)=\mu_x(n_1)\mu_x^{\ast}(n_2)$
> - **Orthogonal:** $r_x(n_1,n_2)=0$
>
> So orthogonal $=$ uncorrelated **plus** $\mu_x(n_1)\mu_x^{\ast}(n_2)=0$ (at least one factor zero-mean). This is exactly why the "for zero-mean" qualifier attaches to the **uncorrelated $\Rightarrow$ orthogonal** step and not to independent $\Rightarrow$ uncorrelated.
>
> At the two-random-variable level of §1.3, we work with **centered** quantities — covariance, the correlation coefficient $\rho$, Cauchy–Schwarz, independence. Against that machinery, orthogonality is just "uncorrelated shifted by a mean product," carrying no new structural content, so §1.3 stops at *uncorrelated*. The term earns its own name only once random variables are viewed as vectors in a Hilbert space with inner product $\langle x,y\rangle = E\lbrace xy^{\ast}\rbrace$. That geometric view pays off specifically in the **process/estimation** setting: it gives white noise its diagonal structure $r_x(l)=\sigma_w^2\delta(l)$ (samples at distinct times are mutually orthogonal — the excitation primitive for every linear model in §4), and it underlies the **orthogonality principle** of LMMSE/Wiener estimation (§7.4, error $\perp$ observations). Since signal processing overwhelmingly deals with zero-mean processes, orthogonal and uncorrelated coincide in practice — leaving nothing to say about orthogonality at the pure RV stage, and making §2.2 the natural place to define it.

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- [2.3 Gaussian Random Sequences](#23-gaussian-random-sequences)
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.3 Gaussian Random Sequences

If all kth-order joint distributions of a process $x(n)$ are jointly Gaussian for every $k$ and every choice of time indices $(n_1, \ldots, n_k)$, then $x(n)$ is called a **Gaussian random sequence**.

Its joint density for any $k$-sample snapshot $\mathbf{x} = [x(n_1), \ldots, x(n_k)]^T$ is:

$$f_x(\mathbf{x}; n_1, \ldots, n_k) = \frac{1}{(2\pi)^{k/2}\lvert\mathbf{R}\rvert^{1/2}} \exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^H \mathbf{R}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

where $\boldsymbol{\mu}$ is the mean vector and $\mathbf{R}$ is the covariance matrix at those time indices.

**Critical property:** A Gaussian process is **completely characterized by its first- and second-order statistics** — the mean $\mu_x(n)$ and the correlation $r_{xx}(n_1, n_2)$. No higher-order statistics are needed. This is why Gaussian process models are so widely used: they are tractable while still capturing the key dependence structure.

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- [2.4 Stationarity](#24-stationarity)
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.4 Stationarity

### Strict-Sense Stationarity (SSS)

> **Definition 2.3 (Stationary of Order $N$).** A process $x(n)$ is stationary of order $N$ if its $N$-th order distribution function is shift-invariant:
>
> $$f_x(x_1, \ldots, x_N;\, n_1, \ldots, n_N) = f_x(x_1, \ldots, x_N;\, n_1+k, \ldots, n_N+k) \quad \forall k$$
>
> If this holds for all $N = 1, 2, \ldots$, the process is **strict-sense stationary (SSS)**.

SSS is a very strong condition — it requires all statistics at all orders to be time-invariant. An IID sequence is SSS.

### Wide-Sense Stationarity (WSS)

For most engineering applications, a weaker form of stationarity is both sufficient and practically verifiable:

> **Definition 2.4 (Wide-Sense Stationarity).** A random signal $x(n)$ is **wide-sense stationary (WSS)** if:
> 1. Its mean is constant: $E\lbrace x(n)\rbrace = \mu_x$ for all $n$
> 2. Its variance is constant: $\text{var}[x(n)] = \sigma_x^2$ for all $n$
> 3. Its autocorrelation depends only on the lag $l = n_1 - n_2$:
>
> $$\boxed{r_x(n_1, n_2) = r_x(n_1 - n_2) = r_x(l) = E\lbrace x(n+l)\, x^{\ast}(n)\rbrace}$$

**Consequence:** For a WSS process, the two-dimensional autocorrelation collapses to a one-dimensional function of lag $l$ alone. The autocovariance is then:

$$\gamma_x(l) = r_x(l) - \lvert\mu_x\rvert^2$$

The **two jointly WSS processes** $x(n)$ and $y(n)$ have a cross-correlation that depends only on lag:

$$r_{xy}(l) = E\lbrace x(n)\, y^{\ast}(n-l)\rbrace$$

> **SSS vs. WSS:** SSS implies WSS, but WSS does not generally imply SSS. The exception is Gaussian processes: for them, WSS $\Leftrightarrow$ SSS, because a Gaussian distribution is completely determined by its first- and second-order moments.

### Properties of the WSS Autocorrelation Sequence

For a WSS process $x(n)$, the autocorrelation sequence $r_x(l)$ satisfies:

**Property 1 (Maximum at zero lag):**
$$\boxed{r_x(0) = \sigma_x^2 + \lvert\mu_x\rvert^2 \ge 0 \quad \text{and} \quad r_x(0) \ge \lvert r_x(l)\rvert \quad \text{for all } l}$$

$r_x(0)$ is the **total average power** — the DC component $\lvert\mu_x\rvert^2$ plus the AC power $\sigma_x^2$. The autocorrelation is always maximum at zero lag.

> **Proof.**
>
> *Part 1: $r_x(0) = \sigma_x^2 + \lvert\mu_x\rvert^2 \ge 0$.*
> By definition at lag $l=0$:
>
> $$r_x(0) = E\bigl\lbrace x(n)\,x^{\ast}(n)\bigr\rbrace  = E\bigl\lbrace \lvert x(n)\rvert^2\bigr\rbrace  = \operatorname{var}(x) + \lvert E\lbrace x\rbrace \rvert^2 = \sigma_x^2 + \lvert\mu_x\rvert^2 \ge 0$$
>
> *Part 2: $r_x(0) \ge \lvert r_x(l)\rvert$ for all $l$.*
> By the Cauchy–Schwarz inequality applied to expectations, $\lvert E\lbrace u\,v^{\ast}\rbrace \rvert^2 \le E\lbrace \lvert u\rvert^2\rbrace \cdot E\lbrace \lvert v\rvert^2\rbrace $. Setting $u = x(n+l)$ and $v = x(n)$:
>
> $$\lvert r_x(l)\rvert^2 = \bigl\lvert E\lbrace x(n+l)\,x^{\ast}(n)\rbrace \bigr\rvert^2 \;\le\; E\bigl\lbrace \lvert x(n+l)\rvert^2\bigr\rbrace  \cdot E\bigl\lbrace \lvert x(n)\rvert^2\bigr\rbrace  = r_x(0)^2$$
>
> Since $r_x(0) \ge 0$, taking square roots gives $r_x(0) \ge \lvert r_x(l)\rvert$. $\blacksquare$

**Property 2 (Conjugate symmetry):**
$$r_x^{\ast}(-l) = r_x(l)$$

For real-valued $x(n)$, this simplifies to $r_x(-l) = r_x(l)$ — the autocorrelation is an **even function**.

**Property 3 (Nonnegative definiteness):** For every $M>0$ and every coefficient vector $\boldsymbol{\alpha}\in\mathbb{C}^M$,

$$\boxed{\sum_{k=0}^{M-1}\sum_{l=0}^{M-1}
\alpha_k^{\ast}\alpha_l\,r_x(k-l)\ge 0.}$$

This property is the precise reason that the power spectral density is nonnegative. The complete logical chain is developed below.

### Why Autocorrelation Is Positive Semidefinite

Form an arbitrary finite linear combination of samples,

$$y=\sum_{k=0}^{M-1}\alpha_k^{\ast}x(n+k).$$

Its squared magnitude cannot be negative, so its expected power must satisfy

$$E\lbrace \lvert y\rvert^2\rbrace \ge 0.$$

Expanding this expectation gives

$$
\begin{aligned}
E\lbrace \lvert y\rvert^2\rbrace 
&=E\!\left\lbrace 
\left(\sum_k\alpha_k^{\ast}x(n+k)\right)
\left(\sum_l\alpha_l x^{\ast}(n+l)\right)
\right\rbrace \\
&=\sum_k\sum_l\alpha_k^{\ast}\alpha_l
E\lbrace x(n+k)x^{\ast}(n+l)\rbrace \\
&=\sum_k\sum_l\alpha_k^{\ast}\alpha_l r_x(k-l)\\
&\ge 0.
\end{aligned}
$$

The last equality uses stationarity: the correlation depends only on the time difference $k-l$. If the $M\times M$ autocorrelation matrix is defined by

$$[\mathbf R_x]_{kl}=r_x(k-l),$$

then the same result is

$$\boxed{\boldsymbol{\alpha}^H\mathbf R_x\boldsymbol{\alpha}
=E\lbrace \lvert y\rvert^2\rbrace \ge0.}$$

Because this holds for every $\boldsymbol{\alpha}$, $\mathbf R_x$ is **positive semidefinite**. It is only *semidefinite*, rather than necessarily positive definite, because a nonzero coefficient vector can sometimes produce $y=0$; for example, the samples may obey an exact linear dependence.

### From the Quadratic Form to a PSD-Weighted Integral

The PSD and autocorrelation are the DTFT pair

$$R_x(e^{j\omega})=\sum_{m=-\infty}^{\infty}r_x(m)e^{-j\omega m},
\qquad
r_x(m)=\frac{1}{2\pi}\int_{-\pi}^{\pi}
R_x(e^{j\omega})e^{j\omega m}\,d\omega.$$

Substitute the inverse DTFT with $m=k-l$ into the quadratic form:

$$
\begin{aligned}
\boldsymbol{\alpha}^H\mathbf R_x\boldsymbol{\alpha}
&=\sum_k\sum_l\alpha_k^{\ast}\alpha_l r_x(k-l)\\
&=\sum_k\sum_l\alpha_k^{\ast}\alpha_l
\frac{1}{2\pi}\int_{-\pi}^{\pi}
R_x(e^{j\omega})e^{j\omega(k-l)}\,d\omega\\
&=\frac{1}{2\pi}\int_{-\pi}^{\pi}R_x(e^{j\omega})
\left[\sum_k\sum_l\alpha_k^{\ast}\alpha_l
e^{j\omega(k-l)}\right]d\omega.
\end{aligned}
$$

Now separate the two indices in the bracket:

$$
\begin{aligned}
\sum_k\sum_l\alpha_k^{\ast}\alpha_l e^{j\omega(k-l)}
&=\left(\sum_k\alpha_k^{\ast}e^{j\omega k}\right)
  \left(\sum_l\alpha_l e^{-j\omega l}\right).
\end{aligned}
$$

Define the DTFT of the coefficient sequence as

$$A(e^{j\omega})=\sum_l\alpha_l e^{-j\omega l}.$$

The first factor is $A^{\ast}(e^{j\omega})$, so the bracket is

$$A^{\ast}(e^{j\omega})A(e^{j\omega})
=\lvert A(e^{j\omega})\rvert^2.$$

Therefore,

$$\boxed{
\boldsymbol{\alpha}^H\mathbf R_x\boldsymbol{\alpha}
=\frac{1}{2\pi}\int_{-\pi}^{\pi}
R_x(e^{j\omega})\lvert A(e^{j\omega})\rvert^2\,d\omega.}$$

The left side is the output power of a finite linear combiner. The right side says the same thing in the frequency domain: the PSD is weighted by the nonnegative squared magnitude $\lvert A\rvert^2$.

### Why Positive Semidefiniteness Forces the PSD to Be Nonnegative

Since the autocorrelation is positive semidefinite, the preceding integral must be nonnegative for **every** finite coefficient sequence:

$$\frac{1}{2\pi}\int_{-\pi}^{\pi}
R_x(e^{j\omega})\lvert A(e^{j\omega})\rvert^2\,d\omega\ge0.$$

Suppose instead that a continuous PSD were negative at some frequency $\omega_0$. It would then be negative throughout a small neighborhood of $\omega_0$. Choose

$$\alpha_k=\frac{1}{\sqrt M}e^{j\omega_0k},
\qquad k=0,\ldots,M-1.$$

Its squared frequency response is

$$\lvert A_M(e^{j\omega})\rvert^2
=\frac{1}{M}\left\lvert
\sum_{k=0}^{M-1}e^{-j(\omega-\omega_0)k}
\right\rvert^2.$$

This is a shifted **Fejér kernel**: it is nonnegative, has total normalized area one, and becomes increasingly concentrated around $\omega_0$ as $M\to\infty$. Consequently,

$$
\frac{1}{2\pi}\int_{-\pi}^{\pi}
R_x(e^{j\omega})\lvert A_M(e^{j\omega})\rvert^2\,d\omega
\longrightarrow R_x(e^{j\omega_0}).
$$

Every integral on the left is a nonnegative quadratic form. Its limit must therefore also be nonnegative, giving

$$\boxed{R_x(e^{j\omega_0})\ge0.}$$

Since $\omega_0$ was arbitrary, the PSD is nonnegative at every frequency. Equivalently, if the PSD were negative in some band, a sufficiently selective filter could isolate that band and would appear to produce negative output power—an impossibility.

### Symmetry and Nonnegativity Play Different Roles

It is important not to attribute nonnegativity merely to the even symmetry of autocorrelation:

- $r_x(m)=r_x^{\ast}(-m)$ ensures that $R_x(e^{j\omega})$ is **real-valued**;
- positive semidefiniteness ensures that $R_x(e^{j\omega})$ is **nonnegative**.

Even symmetry alone is insufficient. For example, the even sequence $r(1)=r(-1)=1$ and $r(m)=0$ otherwise has DTFT

$$R(e^{j\omega})=2\cos\omega,$$

which is negative for part of the frequency range. Therefore this even sequence cannot be a valid autocorrelation sequence.

The complete chain is

$$\boxed{
\text{squared magnitude is nonnegative}
\Rightarrow \text{autocorrelation is positive semidefinite}
\Rightarrow \text{every PSD-weighted output power is nonnegative}
\Rightarrow R_x(e^{j\omega})\ge0.}$$

This equivalence between positive-semidefinite correlation sequences and nonnegative spectral measures is the discrete-time form of **Bochner's theorem**.

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- [2.5 Power Spectral Density (Wiener–Khinchin Theorem)](#25-power-spectral-density-wienerkhinchin-theorem)
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.5 Power Spectral Density (Wiener–Khinchin Theorem)

Section 2.4 built the autocorrelation sequence $r_x(l)$ and showed, through nonnegative definiteness (Property 3) and Bochner's theorem, that its frequency-domain image is real and nonnegative. We now define that image explicitly and collect its properties.

For a zero-mean WSS process with absolutely summable autocorrelation $\sum_l \lvert r_x(l)\rvert < \infty$, the **power spectral density (PSD)** is defined as the DTFT of the autocorrelation sequence:

$$\boxed{R_x(e^{j\omega}) = \sum_{l=-\infty}^{\infty} r_x(l)\, e^{-j\omega l}} \qquad \text{(Wiener–Khinchin theorem)}$$

and the inverse relation:

$$r_x(l) = \frac{1}{2\pi}\int_{-\pi}^{\pi} R_x(e^{j\omega})\, e^{j\omega l}\, d\omega$$

The total average power equals the area under the PSD:

$$E\lbrace \lvert x(n)\rvert^2\rbrace = r_x(0) = \frac{1}{2\pi}\int_{-\pi}^{\pi} R_x(e^{j\omega})\, d\omega$$

### Properties of the PSD

**Property 1 (Real-valued):** $R_x(e^{j\omega}) \in \mathbb{R}$ for all $\omega$ (because $r_x(l) = r_x^{\ast}(-l)$ implies its DTFT is real). For real-valued $x(n)$, additionally $R_x(e^{j\omega}) = R_x(e^{-j\omega})$ — the PSD is an even function.

**Property 2 (Non-negative):**
$$R_x(e^{j\omega}) \ge 0 \quad \forall\omega$$

This follows from the nonnegative definiteness of $r_x(l)$ and has a physical meaning: power cannot be negative at any frequency. A useful derivation: apply a narrow bandpass filter $H(e^{j\omega}) = 1$ near $\omega_c$ and $0$ elsewhere; the output power is $\approx R_x(e^{j\omega_c})\cdot\Delta\omega/\pi \ge 0$, so $R_x(e^{j\omega_c}) \ge 0$.

**Property 3 (Power interpretation):** $R_x(e^{j\omega})\, d\omega/(2\pi)$ is the fraction of total average power in the frequency band $[\omega, \omega+d\omega]$.

### Complex Spectral Density (z-Domain)

The z-transform of the autocorrelation sequence:

$$R_x(z) = \sum_{l=-\infty}^{\infty} r_x(l)\, z^{-l}$$

On the unit circle: $R_x(e^{j\omega}) = R_x(z)\big\vert_{z=e^{j\omega}}$.

From the conjugate symmetry $r_x(l) = r_x^{\ast}(-l)$, for real $r_x(l)$:

$$R_x(z) = R_x\!\left(\frac{1}{z}\right)$$

This **palindrome property** will be central to spectral factorization (§4.2): the poles and zeros of $R_x(z)$ appear in **reciprocal pairs** $\lbrace z_0, 1/z_0\rbrace$.

**Example.** Consider $r_x(l) = a^{\lvert l\rvert}$, $\lvert a\rvert < 1$. Then:

$$R_x(e^{j\omega}) = \frac{1-a^2}{1 + a^2 - 2a\cos\omega}$$

This is a **real, nonnegative, even** function of $\omega$, as required. At $\omega = 0$: $R_x(1) = \frac{1-a^2}{(1-a)^2} = \frac{1+a}{1-a}$, which is large when $a \to 1$ (low-frequency dominated, "colored" spectrum). At $\omega = \pi$: $R_x(-1) = \frac{1-a^2}{(1+a)^2} = \frac{1-a}{1+a}$, which is small — the process has little high-frequency content.

### Cross-Power Spectral Density

$$R_{xy}(e^{j\omega}) = \sum_{l=-\infty}^{\infty} r_{xy}(l)\, e^{-j\omega l}$$

Note: $R_{xy}(e^{j\omega})$ is **complex-valued** in general. The **coherence function** and **magnitude-squared coherence (MSC)**:

$$G_{xy}(e^{j\omega}) = \frac{R_{xy}(e^{j\omega})}{\sqrt{R_x(e^{j\omega}) R_y(e^{j\omega})}}, \qquad 0 \le \lvert G_{xy}(e^{j\omega})\rvert^2 \le 1$$

MSC $= 1$ means perfect linear correlation at that frequency; MSC $= 0$ means no correlation. MSC generalizes the concept of a correlation coefficient to the frequency domain.

### Harmonic Processes

A **harmonic process** consists of a sum of sinusoids with random phases:

$$x(n) = \sum_{k=1}^{M} A_k \cos(\omega_k n + \phi_k)$$

where $\phi_k \sim \text{Uniform}[0, 2\pi]$ are mutually independent. The mean is zero, and the autocorrelation is:

$$r_x(l) = \frac{1}{2}\sum_{k=1}^{M} A_k^2 \cos(\omega_k l)$$

Unlike the regular processes considered so far in §2.5, this autocorrelation **never decays** — it is a sum of undamped cosines — so $\sum_l \lvert r_x(l)\rvert = \infty$ and the absolute-summability assumption behind the ordinary DTFT no longer holds. The PSD therefore exists only in the **distributional (generalized-function) sense**: each nondecaying cosine transforms into a pair of Dirac impulses, and the continuous PSD *curve* degenerates into a **line spectrum** — power concentrated entirely on discrete "spectral lines" at $\pm\omega_k$:

$$R_x(e^{j\omega}) = \frac{\pi}{2} \sum_{k=1}^{M} A_k^2\, \big[\delta(\omega - \omega_k) + \delta(\omega + \omega_k)\big]$$

The impulse strength on each line is proportional to the power $A_k^2/2$ of the corresponding sinusoid; a quick check confirms $r_x(0) = \frac{1}{2\pi}\int_{-\pi}^{\pi} R_x(e^{j\omega})\,d\omega = \frac{1}{2}\sum_k A_k^2$, the total average power, as it must.

> **A line spectrum is not the opposite of a power spectrum — it *is* a power spectrum**, just a degenerate one whose density collapses onto isolated points. The Wiener–Khinchin relation $R_x = \text{DTFT}\lbrace r_x\rbrace$ still holds verbatim; all that changed is that a non-summable $r_x(l)$ forces the transform to contain impulses rather than a bounded continuous function. "Line spectrum" and "continuous spectrum" are thus two ends of the *same* PSD concept, not rival notions — and a general process can carry both at once (a continuous part plus superimposed lines). This distinction resurfaces in §4.1–§4.2: the impulsive (line) component is exactly the **predictable** part of the process, sits on the unit circle as zeros of the spectral density, and is what makes an ordinary spectral factorization break down.

> ![Figure 2.2](./CourseADSP2026/Fig/Chapter_2/fig_2_2.png)
>
> *Figure 2.2 (Textbook Fig. 3.9, p. 112): Time and frequency-domain description of the harmonic process in Example 3.3.5 — $x(n) = \cos(0.1\pi n + \phi_1) + 2\sin(1.5n + \phi_2)$, i.e. $A_1 = 1$ at $\omega_1 = 0.1\pi$ and $A_2 = 2$ at $\omega_2 = 1.5$. (a) A sample realization; (b) the line spectrum; (c) the corresponding power spectrum $R_x(e^{j\omega})$.*
>
> **Why (b) and (c) are drawn as two separate plots.** They encode the *same* second-order information but depict two *different* mathematical objects, plotted on different vertical scales — hence the different graphical conventions (thin bars vs. arrows).
>
> - **(b) Line spectrum — finite numbers.** Each real sinusoid $A_k\cos(\omega_k n)$ splits into two complex exponentials $\tfrac{A_k}{2}e^{\pm j\omega_k n}$, each carrying power $\lvert A_k/2\rvert^2 = \tfrac14 A_k^2$. The bar heights are those per-line *powers*: $\tfrac14 A_2^2 = 1$ at $\pm 1.5$ and $\tfrac14 A_1^2 = 0.25$ at $\pm 0.1\pi$. These are ordinary finite values (a discrete "frequency → power" table); they sum to $\tfrac12(A_1^2 + A_2^2) = 2.5 = r_x(0)$, the total average power.
>
> - **(c) Power spectrum — the PSD as impulses.** This is the actual $R_x(e^{j\omega}) = \tfrac{\pi}{2}\sum_k A_k^2[\delta(\omega-\omega_k)+\delta(\omega+\omega_k)]$. Its *function value* is $\infty$ on each line and $0$ elsewhere, so it cannot be drawn as finite bars — the arrows are the standard Dirac-$\delta$ notation, and their labeled heights denote the impulse **weights (areas)** $\tfrac{\pi}{2}A_k^2$: $2\pi$ at $\pm 1.5$ and $\pi/2$ at $\pm 0.1\pi$.
>
> **The two plots differ by a factor of $2\pi$**, which is exactly the point of showing both. Note $0.25 \times 2\pi = \pi/2$ and $1 \times 2\pi = 2\pi$: the (c) weights equal the (b) heights times $2\pi$. This is the normalization $r_x(0) = \tfrac{1}{2\pi}\int_{-\pi}^{\pi} R_x\,d\omega$ in action —
> $$\underbrace{\tfrac14 A_k^2}_{\text{(b) per-line power}} \;\xrightarrow{\;\times 2\pi\;}\; \underbrace{\tfrac{\pi}{2}A_k^2}_{\text{(c) impulse weight}} \;\xrightarrow{\;\frac{1}{2\pi}\int\;}\; \text{power again.}$$
> So (b) is the *engineering read-out* (which tones are present and how much power each holds — already the $\tfrac{1}{2\pi}$-integrated quantity, read off directly), while (c) embeds the same content in the unified PSD object $R_x(e^{j\omega})$ — the only form that plugs directly into the continuous-$\omega$ machinery (Wiener–Khinchin, the filtering relation $R_y = \lvert H\rvert^2 R_x$, the eigenvalue bounds). This is *not* an opposition between "line" and "power" spectrum: (b) and (c) are two representations of one degenerate PSD, one convenient for reading physics, the other for entering formulas.
>
> *(Caveat on the textbook label: (b) actually plots the per-line **power** $\tfrac14 A_k^2$, not the amplitude $\tfrac{A_k}{2}$. The two coincide at $\pm 1.5$ (both equal $1$) only by coincidence; at $\pm 0.1\pi$ the plotted value is the power $0.25$, not the amplitude $0.5$.)*

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- [2.6 Correlation Matrices of Stationary Processes](#26-correlation-matrices-of-stationary-processes)
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.6 Correlation Matrices of Stationary Processes

Having described the second-order structure in the frequency domain (§2.5), we now return to the time domain and arrange the autocorrelation samples into a matrix. Its eigenvalues, as we will see below, are governed directly by the PSD just defined — the link that later controls adaptive-filter convergence.

For a WSS process, we frequently work with the **autocorrelation matrix** formed from an $M$-sample snapshot vector:

$$\mathbf{x}(n) = [x(n),\ x(n-1),\ \ldots,\ x(n-M+1)]^T$$

The $M\times M$ correlation matrix $\mathbf{R}_x = E\lbrace \mathbf{x}(n)\mathbf{x}^H(n)\rbrace$ is:

$$\mathbf{R}_x = \begin{bmatrix} r_x(0) & r_x(1) & r_x(2) & \cdots & r_x(M-1) \\ r_x^{\ast}(1) & r_x(0) & r_x(1) & \cdots & r_x(M-2) \\ r_x^{\ast}(2) & r_x^{\ast}(1) & r_x(0) & \cdots & r_x(M-3) \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ r_x^{\ast}(M-1) & r_x^{\ast}(M-2) & r_x^{\ast}(M-3) & \cdots & r_x(0) \end{bmatrix}$$

This matrix is:
- **Hermitian**: $\mathbf{R}_x = \mathbf{R}_x^H$ (because $r_x(l) = r_x^{\ast}(-l)$)
- **Toeplitz**: each diagonal (parallel to the main diagonal) has identical entries (because $r_x$ depends only on the lag)
- **Non-negative definite**: $\mathbf{v}^H \mathbf{R}_x \mathbf{v} \ge 0$ for any vector $\mathbf{v}$ (because of Property 3)

> **Why does the Hermitian Toeplitz structure matter?** The Toeplitz structure means that $\mathbf{R}_x$ is fully specified by its first row $[r_x(0), r_x(1), \ldots, r_x(M-1)]$ — only $M$ numbers instead of $M^2$. This enables efficient algorithms like Levinson-Durbin (Chapter 3) to solve $\mathbf{R}_x \mathbf{a} = \mathbf{b}$ in $O(M^2)$ operations instead of the $O(M^3)$ needed for a general matrix.

**Eigenvalue spread and spectral dynamic range (Theorem 3.5):** The eigenvalues $\lambda_i$ of $\mathbf{R}_x$ are bounded by the minimum and maximum of the PSD (defined in §2.5):

$$\min_\omega R_x(e^{j\omega}) \le \lambda_i \le \max_\omega R_x(e^{j\omega}), \quad i = 1, \ldots, M$$

A "flat" power spectrum (white noise) gives all equal eigenvalues; a narrowband process gives widely spread eigenvalues. The **condition number** $\lambda_\text{max}/\lambda_\text{min}$ (eigenvalue spread) directly affects the convergence rate of adaptive algorithms (Chapter 7) — a large spread causes slow convergence with LMS.

> **Where the bound comes from (Rayleigh-quotient derivation).** For any Hermitian matrix, the eigenvalues are the extreme and intermediate values of the **Rayleigh quotient**
>
> $$\lambda_{\min} = \min_{\mathbf{v}\neq \mathbf{0}} \frac{\mathbf{v}^H \mathbf{R}_x \mathbf{v}}{\mathbf{v}^H \mathbf{v}}, \qquad \lambda_{\max} = \max_{\mathbf{v}\neq \mathbf{0}} \frac{\mathbf{v}^H \mathbf{R}_x \mathbf{v}}{\mathbf{v}^H \mathbf{v}},$$
>
> and every $\lambda_i$ lies between these two. So it suffices to bound the quadratic form $\mathbf{v}^H \mathbf{R}_x \mathbf{v}$ for a unit vector $\mathbf{v}$ ($\mathbf{v}^H\mathbf{v}=1$). Writing it out with $(\mathbf{R}_x)_{kl}=r_x(k-l)$ and substituting the inverse-DTFT $r_x(m)=\frac{1}{2\pi}\int_{-\pi}^{\pi} R_x(e^{j\omega})\,e^{j\omega m}\,d\omega$:
>
> $$\mathbf{v}^H \mathbf{R}_x \mathbf{v} = \sum_{k}\sum_{l} v_k^{\ast}\, r_x(k-l)\, v_l = \frac{1}{2\pi}\int_{-\pi}^{\pi} R_x(e^{j\omega}) \left\lvert \sum_k v_k\, e^{-j\omega k} \right\rvert^2 d\omega = \frac{1}{2\pi}\int_{-\pi}^{\pi} R_x(e^{j\omega})\, \lvert V(e^{j\omega})\rvert^2\, d\omega,$$
>
> where $V(e^{j\omega}) = \sum_k v_k e^{-j\omega k}$ is the DTFT of the coefficient vector. By Parseval, the weight $\lvert V(e^{j\omega})\rvert^2 \ge 0$ integrates to $\frac{1}{2\pi}\int_{-\pi}^{\pi}\lvert V\rvert^2 d\omega = \mathbf{v}^H\mathbf{v} = 1$. Hence $\mathbf{v}^H \mathbf{R}_x \mathbf{v}$ is a **weighted average of the PSD** with nonnegative weights summing to one — and any weighted average is trapped between the smallest and largest values being averaged:
>
> $$\min_\omega R_x(e^{j\omega}) \;\le\; \mathbf{v}^H \mathbf{R}_x \mathbf{v} \;\le\; \max_\omega R_x(e^{j\omega}).$$
>
> Since this holds for **every** unit vector — in particular for each eigenvector, where the quotient equals $\lambda_i$ — the bound holds for every eigenvalue. This is the discrete counterpart of the **Grenander–Szegő theorem**: as $M\to\infty$, the eigenvalues of the Toeplitz matrix $\mathbf{R}_x$ populate the interval $[\min_\omega R_x,\, \max_\omega R_x]$ and their empirical distribution converges to that of the PSD sampled on a uniform frequency grid.

**Two extremes.** The bound becomes concrete at the endpoints of the "coloredness" scale:

- **White noise** — the PSD is flat, $R_x(e^{j\omega}) = \sigma_x^2$ for all $\omega$, so $\min_\omega R_x = \max_\omega R_x$ and the enclosing interval collapses to a point. Every eigenvalue equals $\sigma_x^2$; equivalently $\mathbf{R}_x = \sigma_x^2 \mathbf{I}$, and the condition number is $\chi = 1$.
- **Narrowband process** — the PSD has a tall peak and a deep trough, so $\max_\omega R_x \gg \min_\omega R_x$. The eigenvalues spread across a wide interval and $\chi = \lambda_{\max}/\lambda_{\min} \approx (\max_\omega R_x)/(\min_\omega R_x)$ is large. The eigenvalue spread is therefore just the **spectral dynamic range** of the input, read off the PSD curve directly.

**Why this governs LMS convergence (preview of Chapter 7).** Steepest-descent and LMS minimize the mean-square error over a quadratic error surface whose curvature in each principal direction is set by the eigenvalues of $\mathbf{R}_{x}$. The level sets are ellipsoids whose axis-length ratio is

$$\sqrt{\frac{\lambda_{\max}}{\lambda_{\min}}}.$$

- When $\chi \approx 1$ (whitened input), the surface is a nearly spherical bowl — the gradient points almost straight at the minimum and convergence is fast, with a single effective time constant.
- When $\chi \gg 1$ (colored input), the surface is a long, narrow ravine. A common step size must stay small enough for the steep direction (governed by $\lambda_{\max}$) to remain stable, which leaves progress along the shallow direction (governed by $\lambda_{\min}$) painfully slow. The slowest mode has a time constant $\propto 1/\lambda_{\min}$, so the overall convergence time scales with $\chi$.

This is the core motivation for the remedies developed later: **normalized LMS** rescales the step to the instantaneous input power, **RLS** effectively applies $\mathbf{R}_x^{-1}$ and so removes the $\chi$-dependence entirely (at higher cost), and **pre-whitening / transform-domain LMS** reshapes the input spectrum toward flat before adaptation to shrink $\chi$ back toward 1.

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- [2.7 Ergodicity](#27-ergodicity)
- <a href="#28-white-noise" style="color: #a0a0a0;">2.8 White Noise</a>

---

## 2.7 Ergodicity

A fundamental practical problem: in real applications, we never observe the entire ensemble — we have only **one realization** of the process. Can we still estimate ensemble averages from a single finite-length record?

### Ensemble Averages vs. Time Averages

**Ensemble average** (theoretical): freeze time $n_0$, average over all $\zeta$:
$$\mu_x(n_0) = E\lbrace x(n_0)\rbrace \quad \text{(requires the ensemble)}$$

**Time average** (practical): fix the realization $\zeta_k$, average over time:
$$\langle x(n)\rangle = \lim_{N\to\infty} \frac{1}{2N+1} \sum_{n=-N}^{N} x(n, \zeta_k) \quad \text{(only one realization needed)}$$

Any time average is itself a random variable (it depends on which realization $\zeta_k$ was observed).

### Ergodic Processes

> **Definition 2.5 (Ergodic in the Mean).** $x(n)$ is ergodic in the mean if $\langle x(n)\rangle = E\lbrace x(n)\rbrace$, i.e., time averaging equals ensemble averaging.

> **Definition 2.6 (Ergodic in Correlation).** $x(n)$ is ergodic in correlation if
>
> $$\langle x(n)x^{\ast}(n-l)\rangle = E\lbrace x(n)x^{\ast}(n-l)\rbrace = r_x(l).$$

**Physical interpretation:** Ergodicity says that a single typical realization, observed long enough, visits all "states" of the process with the same frequency as the full ensemble would at any fixed time. A random sequence is ergodic in the mean if:

$$\lim_{N\to\infty} E\!\left\lbrace \left\lvert\frac{1}{2N+1}\sum_{n=-N}^{N} x(n) - \mu_x\right\rvert^2\right\rbrace = 0 \qquad \text{(mean-square convergence)}$$

This requires that the **autocovariance sequence decays** sufficiently fast: $\sum_{l=-\infty}^{\infty} \lvert\gamma_x(l)\rvert < \infty$.

> **Stationarity vs. Ergodicity:**
> - **Stationarity** ensures that the statistics of $x(n)$ do not change over time.
> - **Ergodicity** additionally ensures that any single realization, observed long enough, reflects those statistics.
>
> WSS does **not** imply ergodicity. Example: $x(n) = c$, where $c$ is a random constant drawn once and then held fixed forever. $x(n)$ is WSS (mean $E\lbrace c\rbrace$ is constant, autocorrelation $r_x(l) = E\lbrace c^2\rbrace$ doesn't depend on $l$), but it is **not** ergodic in the mean — the time average of any single realization is just $c$ itself, not $E\lbrace c\rbrace$.

In practice, however, almost all stationary processes encountered in engineering applications are also ergodic. So from now on we will use ensemble averages and time averages interchangeably when the process is WSS.

---

**§2 Stochastic Processes and Their Statistical Description**

- <a href="#21-definition-of-a-stochastic-process" style="color: #a0a0a0;">2.1 Definition of a Stochastic Process</a>
- <a href="#22-ensemble-averages-first--and-second-order-statistics" style="color: #a0a0a0;">2.2 Ensemble Averages (First- and Second-Order Statistics)</a>
- <a href="#23-gaussian-random-sequences" style="color: #a0a0a0;">2.3 Gaussian Random Sequences</a>
- <a href="#24-stationarity" style="color: #a0a0a0;">2.4 Stationarity</a>
- <a href="#25-power-spectral-density-wienerkhinchin-theorem" style="color: #a0a0a0;">2.5 Power Spectral Density (Wiener–Khinchin Theorem)</a>
- <a href="#26-correlation-matrices-of-stationary-processes" style="color: #a0a0a0;">2.6 Correlation Matrices of Stationary Processes</a>
- <a href="#27-ergodicity" style="color: #a0a0a0;">2.7 Ergodicity</a>
- [2.8 White Noise](#28-white-noise)

---

## 2.8 White Noise

The simplest possible random sequence is one with no temporal structure:

> **Definition 2.7 (White Noise).** A process $w(n)$ is a (second-order) white noise with mean $\mu_w$ and variance $\sigma_w^2$, written $w(n) \sim \mathrm{WN}(\mu_w, \sigma_w^2)$, if and only if:
>
> $$\boxed{r_w(l) = E\lbrace w(n)w^{\ast}(n-l)\rbrace = \sigma_w^2\, \delta(l)}$$

The autocorrelation is nonzero **only at zero lag** — any two different samples are uncorrelated. Equivalently, the **power spectral density is flat**:

$$\boxed{R_w(e^{j\omega}) = \sigma_w^2, \qquad -\pi \le \omega \le \pi}$$

The name "white" is analogous to white light: all frequencies contribute equally.

**Important variants:**
- **White Gaussian Noise (WGN)**: $w(n) \sim \mathrm{WGN}(\mu_w, \sigma_w^2)$ — additionally, $w(n)$ is Gaussian at each $n$.
- **IID noise** (strict white noise): $w(n) \sim \mathrm{IID}(\mu_w, \sigma_w^2)$ — all samples are statistically independent and identically distributed. IID $\Rightarrow$ WN (because independence implies uncorrelated). WGN is IID.

White noise is the fundamental **building block** for constructing more complex processes. By driving a linear filter with white noise, we can generate a process with any desired autocorrelation structure and spectral shape — the subject of §3 (how a filter reshapes the input spectrum) and §4 (the AR/MA/ARMA signal models built on a white-noise excitation).

---

### Answer to the Guiding Question

**Question.** A passive-sonar buoy monitors the radiated sound of a vessel with a rotating propeller. The blade-rate tone has normalized amplitude $2$ and frequency $\omega_0=\pi/4$ rad/sample; because recording begins at an arbitrary propeller angle, its initial phase $\Theta$ is uniform on $[0,2\pi)$. The hydrophone also records zero-mean white background noise $w(n)$ of variance $1$, independent of the propeller phase. The acoustic record is

$$x(n)=2\cos\!\left(\frac{\pi}{4}n+\Theta\right)+w(n).$$

Is the received sound WSS? Calculate its mean, total power $r_x(0)$, lag-one autocorrelation $r_x(1)$, white spectral-floor level, and the locations and weights of its two spectral lines. For one very long pass-by recording, give the numerical time-average mean, power, and lag-one product expected under ergodicity.

**Answer.**

Averaging over the random phase gives $E\lbrace \cos(\omega_0n+\Theta)\rbrace =0$, and the noise is zero mean, hence $m_x(n)=0$. Independence removes the sinusoid–noise cross terms. Using

$$E_\Theta\lbrace \cos(\alpha+\Theta)\cos(\beta+\Theta)\rbrace =\frac12\cos(\alpha-\beta),$$

we obtain

$$r_x(n_1,n_2)=2\cos\!\left(\frac{\pi}{4}(n_1-n_2)\right)+\delta(n_1-n_2).$$

This depends only on the lag $l=n_1-n_2$, so $x(n)$ is WSS, with

$$r_x(l)=2\cos\!\left(\frac{\pi l}{4}\right)+\delta(l),$$

so the requested values are

$$r_x(0)=3,\qquad r_x(1)=2\cos\!\left(\frac{\pi}{4}\right)=\sqrt2\approx1.414.$$

By Wiener–Khinchin, the cosine produces two spectral lines and the white noise contributes a flat floor:

$$R_x(e^{j\omega})=2\pi\sum_{k\in\mathbb Z}\!\left[\delta\!\left(\omega-\frac{\pi}{4}-2\pi k\right)+\delta\!\left(\omega+\frac{\pi}{4}-2\pi k\right)\right]+1.$$

Thus the continuous spectral floor is exactly $1$, and the spectral-line coefficients are $2\pi$ at $\omega=\pm\pi/4$ (each line contributes unit power). Because $0<\pi/4<\pi$, the oscillatory terms vanish in an infinite time average. **Numerically, the process is WSS; its mean is $0$, power is $3$, lag-one autocorrelation is $\sqrt2\approx1.414$, spectral floor is $1$, and its two line coefficients are $2\pi$ at $\omega=\pm\pi/4$.** An ergodic long record gives the same time-average values $0$, $3$, and $1.414$.

---

# §3 Random Processes through Filters

> 📖 Textbook §3.4 (Linear Systems with Stationary Random Inputs, §3.4.1–§3.4.2)

---

### Guiding Question

An acoustic engineer wants a simple statistical model of late reverberation in a room. Each new sound sample contains an independent unit-variance excitation $w(n)$ plus $80\%$ of the previous reverberant sample, so $x(n)=0.8x(n-1)+w(n)$. Equivalently, the room is modeled by the stable causal filter

$$H(z)=\frac{1}{1-0.8z^{-1}}.$$

Before deploying a simulator, calculate the output mean, variance $r_x(0)$, lag-one autocorrelation $r_x(1)$, and lag-one correlation coefficient. Also calculate the PSD at $\omega=0$ and $\omega=\pi$ and their ratio. Use these numbers to explain why memoryless, flat-spectrum excitation becomes a lowpass, strongly correlated reverberant signal.

The previous section tells us how to describe the input, but not yet how an LTI system transforms its second-order statistics.

---

**§3 Random Processes through Filters**

- [3.1 Time-Domain Analysis](#31-time-domain-analysis)
- <a href="#32-frequency-domain-analysis" style="color: #a0a0a0;">3.2 Frequency-Domain Analysis</a>

---

## 3.1 Time-Domain Analysis

### Setup

When a random process $x(n)$ is applied as the input to a BIBO-stable LTI system with impulse response $h(n)$, each realization $x(n, \zeta_k)$ produces a deterministic output $y(n, \zeta_k) = h(n) \ast x(n, \zeta_k)$. The collection of all output realizations forms the **output stochastic process** $y(n)$.

The fundamental theorem guarantees well-posedness: if $x(n)$ is stationary with $E\lbrace \lvert x(n)\rvert\rbrace < \infty$ and the system is BIBO-stable ($\sum_n \lvert h(n)\rvert < \infty$), then the output $y(n)$ converges absolutely with probability 1 and is also stationary.

### Output Mean

$$\boxed{\mu_y = E\lbrace y(n)\rbrace = \sum_{k=-\infty}^{\infty} h(k)\, E\lbrace x(n-k)\rbrace = \mu_x \sum_{k=-\infty}^{\infty} h(k) = \mu_x\, H(e^{j0})}$$

The DC component of the output is the input DC scaled by the filter's DC gain $H(e^{j0})$.

### Input-Output Cross-Correlation

Postmultiply both sides of $y(n) = \sum_k h(k) x(n-k)$ by $x^{\ast}(n-l)$ and take expectation:

$$r_{yx}(l) = E\lbrace y(n)\, x^{\ast}(n-l)\rbrace = \sum_{k} h(k)\, E\lbrace x(n-k)\, x^{\ast}(n-l)\rbrace = \sum_k h(k)\, r_x(l-k)$$

$$\boxed{r_{yx}(l) = h(l) \ast r_x(l)}$$

Similarly, $r_{xy}(l) = h^{\ast}(-l) \ast r_x(l)$.

### Output Autocorrelation

Continuing the derivation by multiplying $y^{\ast}(n-l)$ from the right:

$$r_y(l) = h(l) \ast r_{xy}(l) = h(l) \ast h^{\ast}(-l) \ast r_x(l) = r_h(l) \ast r_x(l)$$

where

$$r_h(l) = h(l) \ast h^{\ast}(-l) = \sum_n h(n)\, h^{\ast}(n-l)$$

is the **system correlation sequence** (autocorrelation of the impulse response).

$$\boxed{r_y(l) = r_h(l) \ast r_x(l) = \sum_{k} r_h(k)\, r_x(l-k)}$$

> ![Figure 3.1](./CourseADSP2026/Fig/Chapter_2/fig_3_1.png)
>
> *Figure 3.1 (Textbook Fig. 3.10, p. 117): Equivalent cascade interpretation of autocorrelation filtering. The autocorrelation $r_x(l)$ of the input is "filtered" by a two-stage system $h(l)$ and $h^{\ast}(-l)$ (whose combined impulse response is $r_h(l) = h(l)\ast h^{\ast}(-l)$), yielding the output autocorrelation $r_y(l)$.*

> **Interpretation of Figure 3.1:** The output autocorrelation is *not* simply $r_y(l) = h(l) \ast r_x(l)$. Intuitively: filtering $x(n)$ affects correlations at *both* endpoints of the lag. Formally, the autocorrelation is shaped by the **matched pair** of filters $h(l)$ and $h^{\ast}(-l)$ — one forward in time, one backward — whose combined effect is the autocorrelation of the impulse response $r_h(l)$.

### Output Power (Mean-Square Value)

Setting $l = 0$ in the output autocorrelation formula:

$$\boxed{P_y = E\lbrace \lvert y(n)\rvert^2\rbrace = r_y(0) = \sum_{k=-\infty}^{\infty} r_h(k)\, r_x(-k) = \mathbf{h}^H \mathbf{R}_x \mathbf{h}}$$

where the last expression is the **quadratic form** for FIR filters with coefficient vector $\mathbf{h} = [h(0), \ldots, h(M-1)]^T$.

---

**§3 Random Processes through Filters**

- <a href="#31-time-domain-analysis" style="color: #a0a0a0;">3.1 Time-Domain Analysis</a>
- [3.2 Frequency-Domain Analysis](#32-frequency-domain-analysis)

---

## 3.2 Frequency-Domain Analysis

Taking the DTFT/z-transform of the time-domain relationships gives the elegant frequency-domain formulas. All results are collected in Table 2.1.

**Key result for the output PSD:**

$$\boxed{R_y(e^{j\omega}) = \lvert H(e^{j\omega})\rvert^2\, R_x(e^{j\omega})}$$

**In the z-domain:**

$$R_y(z) = H(z)\, H^{\ast}\!\left(\frac{1}{z^{\ast}}\right)\, R_x(z)$$

**Cross-PSDs:**

$$R_{yx}(e^{j\omega}) = H(e^{j\omega})\, R_x(e^{j\omega}), \qquad R_{xy}(e^{j\omega}) = H^{\ast}(e^{j\omega})\, R_x(e^{j\omega})$$

**Table 2.1: Second-order statistics of stationary random sequences through LTI systems**

| Quantity | Time Domain | Frequency Domain | z-Domain |
|----------|------------|-----------------|---------|
| Output | $y(n) = h(n) \ast x(n)$ | — | — |
| Cross (yx) | $r_{yx}(l) = h(l) \ast r_x(l)$ | $R_{yx} = H R_x$ | $R_{yx}(z) = H(z) R_x(z)$ |
| Cross (xy) | $r_{xy}(l) = h^{\ast}(-l) \ast r_x(l)$ | $R_{xy} = H^{\ast} R_x$ | $R_{xy}(z) = H^{\ast}(1/z^{\ast})R_x(z)$ |
| Auto | $r_y(l) = h(l)\ast h^{\ast}(-l)\ast r_x(l)$ | $R_y = \lvert H\rvert^2 R_x$ | $R_y(z) = H(z)H^{\ast}(1/z^{\ast})R_x(z)$ |
| Power | $P_y = \mathbf{h}^H\mathbf{R}_x\mathbf{h}$ | $P_y = \frac{1}{2\pi}\int\lvert H\rvert^2 R_x d\omega$ | — |

> **Key insight from $R_y(e^{j\omega}) = \lvert H(e^{j\omega})\rvert^2 R_x(e^{j\omega})$:**
>
> The output PSD is the input PSD **weighted** by the squared magnitude response of the filter. The filter **shapes** the spectrum. This is the fundamental reason for "colored noise" — white noise ($R_x = \sigma_w^2$, flat) passed through a filter $H(z)$ produces "colored" noise $R_y = \sigma_w^2 \lvert H(e^{j\omega})\rvert^2$ with a spectral shape matching $\lvert H\rvert^2$.
>
> Conversely: if we know $R_x$ and $R_y$, we can identify $\lvert H(e^{j\omega})\rvert^2 = R_y/R_x$ — this is the foundation of **blind deconvolution** and system identification. However, we can only recover the **magnitude** of $H$, not its phase, from the autocorrelations alone. To recover the phase, we need the **cross-spectrum** $R_{xy}$.

### Output Variance Calculation Example

**Example:** White noise $w(n) \sim \mathrm{WN}(0, \sigma_w^2)$ is filtered by $H(z) = 1/(1 - a z^{-1})$, $\lvert a\rvert < 1$ (a first-order IIR).

Output PSD: $R_y(e^{j\omega}) = \sigma_w^2 \lvert H(e^{j\omega})\rvert^2 = \frac{\sigma_w^2}{\lvert 1 - ae^{-j\omega}\rvert^2} = \frac{\sigma_w^2}{1 + a^2 - 2a\cos\omega}$

Output autocorrelation: $r_y(l) = \frac{\sigma_w^2}{1-a^2}\, a^{\lvert l\rvert}$

Output power: $r_y(0) = \frac{\sigma_w^2}{1 - a^2}$

This confirms that the variance of a first-order AR process driven by white noise of variance $\sigma_w^2$ is $\sigma_w^2/(1-a^2)$, which grows as $a \to 1$ (pole approaching the unit circle → near-instability → large variance).

---

### Answer to the Guiding Question

**Question.** An acoustic engineer wants a simple statistical model of late reverberation in a room. Each new sound sample contains an independent unit-variance excitation $w(n)$ plus $80\%$ of the previous reverberant sample, so $x(n)=0.8x(n-1)+w(n)$. Equivalently, the room is modeled by the stable causal filter

$$H(z)=\frac{1}{1-0.8z^{-1}}.$$

Before deploying a simulator, calculate the output mean, variance $r_x(0)$, lag-one autocorrelation $r_x(1)$, and lag-one correlation coefficient. Also calculate the PSD at $\omega=0$ and $\omega=\pi$ and their ratio. Use these numbers to explain why memoryless, flat-spectrum excitation becomes a lowpass, strongly correlated reverberant signal.

**Answer.**

The input has $m_w=0$ and $R_w(e^{j\omega})=1$. A stable LTI filter preserves WSS, and its output mean is

$$m_x=H(1)m_w=0.$$

The frequency-domain filtering law gives

$$R_x(e^{j\omega})=\lvert H(e^{j\omega})\rvert^2R_w(e^{j\omega})
=\frac{1}{\lvert1-0.8e^{-j\omega}\rvert^2}
=\frac{1}{1.64-1.6\cos\omega}.$$

The inverse DTFT, or the time-domain convolution $r_x=h\ast r_w\ast h^{\ast}(-n)$, yields

$$r_x(l)=\frac{0.8^{\lvert l\rvert}}{1-0.8^2}=\frac{25}{9}(0.8)^{\lvert l\rvert}.$$

Therefore the output variance, lag-one autocorrelation, and lag-one correlation coefficient are

$$\sigma_x^2=r_x(0)=\frac{25}{9}\approx2.778,$$

$$r_x(1)=\frac{20}{9}\approx2.222,\qquad \rho_x(1)=\frac{r_x(1)}{r_x(0)}=0.8.$$

At the two requested frequencies,

$$R_x(e^{j0})=\frac{1}{(1-0.8)^2}=25,$$

$$R_x(e^{j\pi})=\frac{1}{(1+0.8)^2}=\frac{25}{81}\approx0.309.$$

The low-to-high-frequency PSD ratio is therefore exactly $81$. **Numerically, the output mean is $0$, its variance is $2.778$, adjacent samples have correlation coefficient $0.8$, and zero-frequency power density is $81$ times the Nyquist-frequency value.** The pole at $0.8$ explains both the lowpass shape and the strong temporal memory.

---

# §4 Spectral Factorization

> 📖 Textbook §2.4 (Minimum-Phase and System Invertibility) · §3.5.2 (Whitening and Innovations)

---

### Guiding Question

An underwater-acoustics laboratory has estimated the normal ambient-noise spectrum at a seabed hydrophone. To test a passive-sonar detector, it needs a causal real-time generator that produces realistic ocean background noise from unit-variance white noise; during deployment, it also wants an inverse prefilter that turns the normal background into white residuals so that weak transient sounds from a target stand out more clearly. After normalization, the target PSD is

$$R_x(z)=\frac{1}{(1-0.5z^{-1})(1-0.5z)}.$$

Give the numerical recursion coefficient of a causal, stable, minimum-phase noise generator and the numerical coefficient of its causal whitening filter. What variance and flat PSD level should the whitened residual have? Could a different generator reproduce the same hydrophone PSD, and why should the laboratory select the minimum-phase design?

§3 solves the forward problem “filter $\rightarrow$ spectrum.” This inverse problem requires the new factorization ideas of §4.

---

**§4 Spectral Factorization**

- [4.1 The Central Question](#41-the-central-question)
- <a href="#42-pole-zero-structure-of-the-psd" style="color: #a0a0a0;">4.2 Pole-Zero Structure of the PSD</a>
- <a href="#43-minimum-phase-spectral-factor" style="color: #a0a0a0;">4.3 Minimum-Phase Spectral Factor</a>
- <a href="#44-innovations-representation" style="color: #a0a0a0;">4.4 Innovations Representation</a>

---

## 4.1 The Central Question

The output PSD formula $R_y(z) = H(z) H^{\ast}(1/z^{\ast}) R_x(z)$ invites a reverse question:

> Given a non-negative PSD $R_x(z)$ (or equivalently, a positive semi-definite autocorrelation sequence $r_x(l)$), can we write it as $R_x(z) = H_+(z) H_+^{\ast}(1/z^{\ast})$ for some **minimum-phase** filter $H_+(z)$?

### How This Question Follows from the Previous Section

The previous section studied the **forward filtering problem**. If a WSS input $u(n)$ is passed through an LTI filter $H(z)$, then the output $x(n)$ has PSD

$$R_x(z)=H(z)H^{\ast}\!\left(\frac{1}{z^{\ast}}\right)R_u(z).$$

In particular, let the input be white noise $w(n)$ with variance $\sigma_w^2$. Since its PSD is flat,

$$R_w(z)=\sigma_w^2,$$

the output PSD becomes

$$R_x(z)=\sigma_w^2 H(z)H^{\ast}\!\left(\frac{1}{z^{\ast}}\right),$$

or, on the unit circle,

$$R_x(e^{j\omega})=\sigma_w^2\lvert H(e^{j\omega})\rvert^2.$$

Thus, a filter transforms spectrally flat white noise into a process with a shaped, or "colored," spectrum. Spectral factorization asks whether this interpretation can be reversed:

$$\boxed{\text{Given }R_x \quad \Longrightarrow \quad \text{find a white-noise shaping filter }H_+.}$$

Equivalently, can every admissible PSD be interpreted as the output spectrum of a causal stable filter driven by white noise? If the factorization exists, the corresponding stochastic model is

$$x(n)=H_+(z)w(n), \qquad w(n)\sim \mathrm{WN}(0,\sigma_0^2),$$

with

$$R_x(z)=\sigma_0^2H_+(z)H_+^{\ast}\!\left(\frac{1}{z^{\ast}}\right).$$

The formulation in terms of $r_x(l)$ is equivalent because the autocorrelation sequence and the PSD are a Fourier-transform pair:

$$R_x(e^{j\omega})=\sum_{l=-\infty}^{\infty}r_x(l)e^{-j\omega l}.$$

### Why Require a Minimum-Phase Factor?

The PSD determines only the **squared magnitude** $\lvert H(e^{j\omega})\rvert^2$, not the phase of $H(e^{j\omega})$. Consequently, without an additional constraint, the spectral factor is generally not unique. For example, reflecting a zero across the unit circle changes the phase response but, after the appropriate gain adjustment, leaves the magnitude response unchanged. Multiplication by an all-pass filter likewise changes phase without changing magnitude.

Requiring $H_+(z)$ to be **minimum-phase** selects a canonical factor from all filters having the same magnitude response: its zeros lie inside the unit circle, and under the usual causal-stable assumptions both $H_+(z)$ and its inverse $1/H_+(z)$ are causal and stable. This requirement therefore provides:

- **uniqueness** of the spectral factor, apart from a constant unit-magnitude phase factor (removed by choosing a positive real gain);
- a **causal stable shaping filter** that generates $x(n)$ from white noise; and
- a **causal stable whitening filter** $1/H_+(z)$ that recovers the innovation $w(n)$ from $x(n)$.

The logical transition is therefore

$$\underbrace{H(z)\text{ and an input PSD}}_{\text{known}}
\xrightarrow{\text{forward filtering}}
\underbrace{\text{output PSD}}_{\text{computed}},$$

followed by

$$\underbrace{\text{a PSD }R_x(z)}_{\text{known}}
\xrightarrow{\text{spectral factorization}}
\underbrace{\text{its minimum-phase shaping filter }H_+(z)}_{\text{recovered}}.$$

The answer is **yes** for any rational PSD satisfying the Paley–Wiener condition, and the factorization is **unique** if we require $H_+(z)$ to be minimum-phase (all zeros inside the unit circle). This is the **spectral factorization theorem**.

---

**§4 Spectral Factorization**

- <a href="#41-the-central-question" style="color: #a0a0a0;">4.1 The Central Question</a>
- [4.2 Pole-Zero Structure of the PSD](#42-pole-zero-structure-of-the-psd)
- <a href="#43-minimum-phase-spectral-factor" style="color: #a0a0a0;">4.3 Minimum-Phase Spectral Factor</a>
- <a href="#44-innovations-representation" style="color: #a0a0a0;">4.4 Innovations Representation</a>

---

## 4.2 Pole-Zero Structure of the PSD

From Chapter 1, we know that for real autocorrelation sequences, $R_x(z) = R_x(1/z)$ — poles and zeros appear in **reciprocal pairs** $\lbrace z_0, 1/z_0\rbrace$. Combined with Hermitian symmetry $r_x(l) = r_x(-l)$ (real sequences), poles and zeros also appear in **conjugate pairs** $\lbrace z_0, z_0^{\ast}\rbrace$. Therefore, poles and zeros of $R_x(z)$ come in **quadruples**: $\lbrace z_0,\ z_0^{\ast},\ 1/z_0,\ 1/z_0^{\ast}\rbrace$.

On the unit circle ($\lvert z_0\rvert = 1$), conjugate reciprocals coincide ($z_0^{\ast} = 1/z_0$ for $\lvert z_0\rvert=1$), so zeros on the unit circle appear in conjugate pairs with **even multiplicity** (to maintain $R_x(e^{j\omega}) \ge 0$).

### What Does “Even Multiplicity” Mean?

The **multiplicity** of a zero tells us how many times its factor is repeated. If a function contains

$$R_x(z)=(z-z_0)^mQ(z), \qquad Q(z_0)\ne0,$$

then $z_0$ is a zero of multiplicity $m$:

- $m=1$: a **simple** zero;
- $m=2$: a **double** zero;
- $m=3$: a **triple** zero; and so on.

“Even multiplicity” means that $m$ must be an even integer, such as $2,4,6,\ldots$. Thus, saying that a unit-circle zero has even multiplicity means that its factor occurs as

$$(z-z_0)^2,\quad (z-z_0)^4,\quad\ldots,$$

rather than as $(z-z_0)$ or $(z-z_0)^3$.

To see why, parameterize the unit circle by $z=e^{j\omega}$ and suppose that $z_0=e^{j\omega_0}$. Near $\omega_0$, a real rational PSD behaves locally like

$$R_x(e^{j\omega})\approx C(\omega-\omega_0)^m,$$

for some nonzero real constant $C$. If $m$ is odd, $(\omega-\omega_0)^m$ changes sign as $\omega$ passes through $\omega_0$. The spectrum would cross the horizontal axis and become negative on one side, contradicting

$$R_x(e^{j\omega})\ge0.$$

If $m$ is even, the local factor has the same sign on both sides. The PSD merely touches zero and turns back upward:

$$
\begin{array}{ccl}
m=1&:&C(\omega-\omega_0)\quad\text{crosses zero and changes sign},\\
m=2&:&C(\omega-\omega_0)^2\quad\text{touches zero and remains nonnegative}.
\end{array}
$$

A simple example is

$$R_x(z)=2-z-z^{-1}=-\frac{(z-1)^2}{z}.$$

The point $z_0=1$ lies on the unit circle and is a **double zero** because the factor $(z-1)^2$ occurs. On the unit circle,

$$R_x(e^{j\omega})=2-2\cos\omega
=4\sin^2\!\left(\frac{\omega}{2}\right)\ge0.$$

Near $\omega=0$, this behaves like $\omega^2$, so the curve touches zero without becoming negative.

The same conclusion is also visible directly from spectral factorization. If $H(z)$ has a zero at a unit-circle point $z_0$, then its conjugate-reciprocal factor $H^{\ast}(1/z^{\ast})$ has a zero at the same point because

$$\frac{1}{z_0^{\ast}}=z_0 \qquad (\lvert z_0\rvert=1).$$

Therefore the two factors contribute at least two copies of the zero to

$$R_x(z)=H(z)H^{\ast}\!\left(\frac{1}{z^{\ast}}\right),$$

making it a double zero; if $H$ contains the zero twice, the PSD contains it four times, and so forth.

Finally, **conjugate pairing** and **even multiplicity** describe different facts. For a real process, a non-real unit-circle zero $z_0=e^{j\omega_0}$ is accompanied by the conjugate zero $z_0^{\ast}=e^{-j\omega_0}$. Nonnegativity then requires **each** of these locations to have even multiplicity. For example, $z_0$ may be a double zero and $z_0^{\ast}$ another double zero.

---

**§4 Spectral Factorization**

- <a href="#41-the-central-question" style="color: #a0a0a0;">4.1 The Central Question</a>
- <a href="#42-pole-zero-structure-of-the-psd" style="color: #a0a0a0;">4.2 Pole-Zero Structure of the PSD</a>
- [4.3 Minimum-Phase Spectral Factor](#43-minimum-phase-spectral-factor)
- <a href="#44-innovations-representation" style="color: #a0a0a0;">4.4 Innovations Representation</a>

---

## 4.3 Minimum-Phase Spectral Factor

> **Theorem 2.1 (Spectral Factorization).** Any real-valued PSD $R_x(z)$ of a rational form can be uniquely factored as:
>
> $$\boxed{R_x(z) = \sigma_0^2\, H_+(z)\, H_+^{\ast}\!\left(\frac{1}{z^{\ast}}\right)}$$
>
> where $H_+(z)$ is **minimum-phase** (all zeros and poles strictly inside the unit circle), and $\sigma_0^2 > 0$ is a real positive scalar.

On the unit circle: $R_x(e^{j\omega}) = \sigma_0^2 \lvert H_+(e^{j\omega})\rvert^2$.

**Construction:** From each quadruple $\lbrace z_0, z_0^{\ast}, 1/z_0, 1/z_0^{\ast}\rbrace$:
- Assign the **inner pair** $\lbrace 1/z_0^{\ast}, 1/z_0\rbrace$ to $H_+(z)$ (inside the unit circle)
- The **outer pair** $\lbrace z_0, z_0^{\ast}\rbrace$ goes to $H_+^{\ast}(1/z^{\ast})$ automatically

**Physical meaning of $H_+(z)$:** The minimum-phase spectral factor $H_+(z)$ is the **causal shaping filter** that generates the process $x(n)$ from white noise:

$$x(n) = H_+(z)\, w(n), \quad w(n) \sim \mathrm{WN}(0, \sigma_0^2)$$

This interpretation follows directly by reversing the filtering relation developed in the previous section. For a WSS input $u(n)$ passed through an LTI filter $H(z)$,

$$x(n)=H(z)u(n)
\quad\Longrightarrow\quad
R_x(z)=H(z)H^{\ast}\!\left(\frac{1}{z^{\ast}}\right)R_u(z).$$

White noise has autocorrelation and PSD

$$r_w(l)=\sigma_0^2\delta(l)
\quad\Longleftrightarrow\quad
R_w(z)=\sigma_0^2,$$

so its spectrum is flat: it contains equal power per unit frequency and has no spectral coloring. If this white noise is passed through $H_+(z)$, the output PSD is

$$
\begin{aligned}
R_x(z)
&=H_+(z)R_w(z)H_+^{\ast}\!\left(\frac{1}{z^{\ast}}\right)\\
&=\sigma_0^2H_+(z)H_+^{\ast}\!\left(\frac{1}{z^{\ast}}\right).
\end{aligned}
$$

This is exactly the expression supplied by the spectral factorization theorem. Therefore the theorem is not merely an algebraic decomposition of $R_x(z)$: it constructs a linear stochastic model whose output has the prescribed PSD. The logical relationship with the preceding filtering results is

$$
\underbrace{H(z),\ R_u(z)}_{\text{known}}
\xrightarrow{\text{forward filtering}}
\underbrace{R_x(z)}_{\text{computed}},
\qquad
\underbrace{R_x(z)}_{\text{known}}
\xrightarrow{\text{spectral factorization}}
\underbrace{H_+(z)}_{\text{recovered shaping filter}}.
$$

In words, $H_+(z)$ reshapes the flat spectrum of white noise into the colored spectrum $R_x(e^{j\omega})$:

$$
\underbrace{R_w(e^{j\omega})=\sigma_0^2}_{\text{flat white spectrum}}
\xrightarrow{\ \lvert H_+(e^{j\omega})\rvert^2\ }
\underbrace{R_x(e^{j\omega})}_{\text{desired colored spectrum}}.
$$

The PSD determines only $\lvert H(e^{j\omega})\rvert^2$, not the phase of $H(e^{j\omega})$. Hence many filters, differing for example by an all-pass factor, can produce the same PSD. Selecting the minimum-phase factor $H_+(z)$ chooses the canonical realization: subject to the usual normalization of a positive real leading gain, it is unique, causal, and stable, and its inverse is also causal and stable.

There is also an important statistical qualification. Starting from the PSD alone, the construction guarantees that the generated output has the same autocorrelation, and hence the same **second-order statistics**, as the specified process $x(n)$. It does not in general determine all higher-order distributions. If $x(n)$ is Gaussian, however, its mean and covariance determine all of its finite-dimensional distributions, so the shaping-filter model specifies the full Gaussian process law rather than only a second-order-equivalent process.

Its inverse $1/H_+(z)$ is the **whitening filter**. To make this statement explicit, define the output of the inverse filter as

$$\widetilde{w}(n)\triangleq \frac{1}{H_+(z)}x(n).$$

Applying the LTI input-output PSD relation to this inverse filter gives

$$
\begin{aligned}
R_{\widetilde{w}}(z)
&\triangleq \frac{1}{H_+(z)}\,R_x(z)\,
\frac{1}{H_+^{\ast}(1/z^{\ast})}\\
&=\frac{1}{H_+(z)}
\left[\sigma_0^2H_+(z)H_+^{\ast}\!\left(\frac{1}{z^{\ast}}\right)\right]
\frac{1}{H_+^{\ast}(1/z^{\ast})}\\
&=\sigma_0^2.
\end{aligned}
$$

Thus $\widetilde{w}(n)$ has a flat PSD and is therefore white, with variance $\sigma_0^2$. For the shaping model $x(n)=H_+(z)w(n)$, causal stable invertibility further gives $\widetilde{w}(n)=w(n)$.

---

**§4 Spectral Factorization**

- <a href="#41-the-central-question" style="color: #a0a0a0;">4.1 The Central Question</a>
- <a href="#42-pole-zero-structure-of-the-psd" style="color: #a0a0a0;">4.2 Pole-Zero Structure of the PSD</a>
- <a href="#43-minimum-phase-spectral-factor" style="color: #a0a0a0;">4.3 Minimum-Phase Spectral Factor</a>
- [4.4 Innovations Representation](#44-innovations-representation)

---

## 4.4 Innovations Representation

A **regular** (non-predictable) stationary process $x(n)$ admits an **innovations representation**:

$$\boxed{x(n) = H_+(z)\, e(n)}$$

where $e(n)$ is the **innovations process** (white noise with variance $\sigma_e^2 = \sigma_0^2$) and $H_+(z)$ is the causal minimum-phase spectral factor. The innovations process $e(n)$ represents the truly new, unpredictable information added to the process at each time step.

**White noise processes** are their own innovations — they are completely non-predictable.

**Example of a process not covered by ordinary spectral factorization:** Consider the random-phase sinusoidal process

$$x_s(n)=A_0\cos(\omega_0n+\phi_0),$$

where $\phi_0$ is uniformly distributed on $[0,2\pi)$. Its autocorrelation and PSD are

$$r_{x_s}(l)=\frac{A_0^2}{2}\cos(\omega_0l),$$

$$
R_{x_s}(e^{j\omega})
=\frac{\pi A_0^2}{2}
\sum_{m=-\infty}^{\infty}
\left[
\delta(\omega-\omega_0-2\pi m)
+\delta(\omega+\omega_0-2\pi m)
\right].
$$

Thus the spectrum contains **Dirac impulses (spectral lines)** at $\omega=\pm\omega_0$ modulo $2\pi$. Formally, these lines are associated with poles on the unit circle at $z=e^{\pm j\omega_0}$, not zeros. More precisely, because $r_{x_s}(l)$ does not decay, its bilateral z-transform has no ordinary annular region of convergence; the PSD must be interpreted as a generalized function rather than as an ordinary rational spectral density. Consequently, the usual causal-stable spectral factorization theorem for a regular process does not apply.

A purely sinusoidal process is completely predictable from its past and has zero innovations variance. However, if a sinusoidal component is added to a regular stochastic component,

$$x(n)=x_r(n)+x_s(n),$$

only the sinusoidal component is perfectly predictable. The regular component $x_r(n)$ still contributes new innovations, so the innovations variance of the complete process need not be zero.

---

### Answer to the Guiding Question

**Question.** An underwater-acoustics laboratory has estimated the normal ambient-noise spectrum at a seabed hydrophone. To test a passive-sonar detector, it needs a causal real-time generator that produces realistic ocean background noise from unit-variance white noise; during deployment, it also wants an inverse prefilter that turns the normal background into white residuals so that weak transient sounds from a target stand out more clearly. After normalization, the target PSD is

$$R_x(z)=\frac{1}{(1-0.5z^{-1})(1-0.5z)}.$$

Give the numerical recursion coefficient of a causal, stable, minimum-phase noise generator and the numerical coefficient of its causal whitening filter. What variance and flat PSD level should the whitened residual have? Could a different generator reproduce the same hydrophone PSD, and why should the laboratory select the minimum-phase design?

**Answer.**

The PSD is already in conjugate-reciprocal form:

$$R_x(z)=H_+(z)H_+^{\ast}(1/z^{\ast}),\qquad H_+(z)=\frac{1}{1-0.5z^{-1}}.$$

This conclusion uses two results, in the following order. First, the **spectral factorization theorem** states that a regular rational PSD can be written as

$$R_x(z)=\sigma_w^2H_+(z)H_+^{\ast}(1/z^{\ast}),$$

where $H_+(z)$ is the causal, stable, minimum-phase spectral factor. By the LTI input--output PSD relation, driving this filter by white noise of variance $\sigma_w^2$ therefore produces a process having exactly the prescribed PSD. Here there is no scalar factor in front of $H_+H_+^{\ast}$, so $\sigma_w^2=1$.

Second, the **Wold--Kolmogorov innovations representation theorem** says that, for a regular (purely nondeterministic) stationary process, the canonical minimum-phase spectral factor realizes the process from its one-step innovations. Because $H_+^{-1}(z)$ is causal, the recovered input

$$w(n)=H_+^{-1}(z)x(n)$$

depends only on $x(n),x(n-1),\ldots$ and is orthogonal to the entire past $\{x(n-1),x(n-2),\ldots\}$. Thus it is not merely an arbitrary white driving noise: it is the one-step prediction error (innovation). Hence, with unit-variance innovations $w(n)$,

$$x(n)=H_+(z)w(n),\qquad x(n)=0.5x(n-1)+w(n).$$

The second equality follows algebraically by multiplying the first one by $1-0.5z^{-1}$:

$$(1-0.5z^{-1})x(n)=w(n)
\quad\Longleftrightarrow\quad
x(n)-0.5x(n-1)=w(n).$$

The pole of $H_+$ is at $z=0.5$, inside the unit circle, so the factor is causal and stable. It has no finite zeros, hence it is minimum phase. Its causal stable inverse is the whitening filter

$$W(z)=H_+^{-1}(z)=1-0.5z^{-1},$$

The equality $e(n)=w(n)$ follows from the fact that the whitening filter is the exact inverse of the shaping filter. Starting from the generating model

$$x(n)=H_+(z)w(n),$$

apply $W(z)=H_+^{-1}(z)$ to both sides:

$$
\begin{aligned}
e(n)
&\triangleq W(z)x(n)\\
&=H_+^{-1}(z)H_+(z)w(n)\\
&=w(n),
\end{aligned}
$$

where the last step uses $H_+^{-1}(z)H_+(z)=1$. The same cancellation is visible directly from the generator recursion. Since

$$x(n)=0.5x(n-1)+w(n),$$

moving the predictable term $0.5x(n-1)$ to the left gives

$$e(n)=W(z)x(n)=x(n)-0.5x(n-1)=w(n).$$

Thus $e(n)$ is not a separate noise sequence introduced without justification: it is the original driving noise recovered by exactly undoing the shaping filter. The equality is understood for the stationary steady-state model, or with compatible filter initial conditions.

The variance follows immediately from the last equality. At the start of the construction, $w(n)$ was specified to be **unit-variance** white noise, so

$$E\{w(n)\}=0,
\qquad E\{|w(n)|^2\}=\operatorname{var}[w(n)]=1.$$

Since the whitening operation recovers exactly the same sequence, $e(n)=w(n)$, it follows that

$$\operatorname{var}[e(n)]
=E\{|e(n)|^2\}
=E\{|w(n)|^2\}=1.$$

The same result can be checked from the PSD. Unit-variance white noise has autocorrelation

$$r_e(l)=\delta(l),$$

and hence a constant PSD

$$R_e(e^{j\omega})=\sum_{l=-\infty}^{\infty}r_e(l)e^{-j\omega l}=1.$$

Conversely, the variance is the zero-lag autocorrelation, which is the integral of the PSD:

$$
\operatorname{var}[e(n)]=r_e(0)
=\frac{1}{2\pi}\int_{-\pi}^{\pi}R_e(e^{j\omega})\,d\omega
=\frac{1}{2\pi}\int_{-\pi}^{\pi}1\,d\omega=1.
$$

Thus the output $e(n)$ is the **innovation**: the new component of $x(n)$ that cannot be linearly predicted from its past. Both its variance and its flat PSD level equal $1$. An all-pass factor $A(z)$ with $\lvert A(e^{j\omega})\rvert=1$ could be multiplied into $H_+$ without changing the PSD, because magnitude squared discards phase. The minimum-phase choice is preferred because both the shaping filter and its inverse are causal and stable.

**Numerically, the generator is $x(n)=0.5x(n-1)+w(n)$, the whitener is $e(n)=x(n)-0.5x(n-1)$, and the whitened residual has variance and PSD level both equal to $1$.**

---

# §5 Special Types of Random Processes

> 📖 Textbook §4.1–§4.3 (Linear Signal Models: All-Pole, All-Zero, Pole-Zero); §3.3.6 (Harmonic Processes)

---

### Guiding Question

An underwater-acoustics engineer wants compact generators for two measured signals. Dataset $a$ is low-frequency machinery noise from a distant vessel, whose successive hydrophone samples remain correlated for many lags; dataset $b$ is an active-sonar return formed by a direct echo plus one one-sample-delayed seabed echo. After removing their means, long-term measurements give $r_a(l)=4(0.6)^{\lvert l\rvert}$ and $r_b(0)=5$, $r_b(\pm1)=2$, $r_b(l)=0$ for $\lvert l\rvert>1$. Which first-order model—AR or MA—fits each signal? Calculate every model coefficient and driving-noise variance. Then calculate $R_a(e^{j0})$, $R_a(e^{j\pi})$, $R_b(e^{j0})$, and $R_b(e^{j\pi})$, and determine whether the MA echo coefficient is unique.

The previous sections guarantee that shaping-filter descriptions exist, but they do not tell us how to recognize or recover a compact finite-parameter model from correlation data.

---

The spectral factorization framework tells us that a regular WSS process can be interpreted as white noise passed through a causal shaping filter. In general that filter may require infinitely many coefficients. Section 5 asks whether its second-order behavior can instead be represented, or approximated, by a **finite number of parameters** using AR, MA, or ARMA models.

### Why Study AR, MA, and ARMA Models?

Suppose that a real-world random signal $x(n)$ is observed, but its PSD $R_x(e^{j\omega})$ and its generating mechanism are unknown. There are two closely related ways to use the models in this section.

**1. Generative interpretation (forward problem).** Choose a simple linear filter $H(z)$ and drive it with white noise:

$$
w(n)\xrightarrow{\;H(z)\;}x(n),
\qquad
R_x(e^{j\omega})=\sigma_w^2\lvert H(e^{j\omega})\rvert^2.
$$

The poles and zeros of $H(z)$ provide an interpretable mechanism for creating a colored random signal: poles create resonances and long memory, whereas zeros create spectral notches and finite-memory cancellation. Once the parameters are specified, the model can generate simulated signals having the desired autocorrelation and PSD.

**2. Parametric modeling and spectral estimation (inverse problem).** Given only a finite record

$$x(0),x(1),\ldots,x(N-1),$$

estimate a small parameter set

$$
\lbrace a_1,\ldots,a_p,\;b_1,\ldots,b_q,\;\sigma_w^2\rbrace ,
$$

and use it to estimate the PSD:

$$
\widehat{R}_x(e^{j\omega})
=\widehat{\sigma}_w^2
\frac{\lvert\widehat{B}(e^{j\omega})\rvert^2}
{\lvert\widehat{A}(e^{j\omega})\rvert^2}.
$$

This is called **parametric spectral estimation**. Instead of estimating the PSD independently at many frequency bins, it describes the whole spectral curve using only $p+q+1$ parameters. When the model order is modest and appropriate, this can reveal sharp peaks from a short or noisy data record more clearly than a nonparametric periodogram.

The fitted model should usually be understood as a useful **second-order approximation**, not proof that the physical source literally contains an AR or MA recursion. Different physical systems can have the same PSD, and PSD/autocorrelation alone contain no phase information with which to identify a unique shaping filter. A model becomes a physical claim only when additional domain knowledge justifies that interpretation.

### Typical Examples

| Observed process | Useful model | What the parameters represent | What the model is used for |
|---|---|---|---|
| Short segment of voiced speech | AR | Pole pairs approximate vocal-tract formant resonances | Formant estimation, speech coding, linear prediction |
| Mechanical vibration near structural modes | AR or ARMA | Poles locate resonant frequencies and damping; zeros represent anti-resonances | Modal monitoring and fault detection |
| A measured sensor noise sequence with short-lived correlation | MA | Delayed innovation terms reproduce a finite correlation span | Colored-noise simulation and covariance modeling |
| Communication channel or acoustic response containing resonances and notches | ARMA | Poles model resonances; zeros model cancellations or notches | Compact channel/noise modeling and equalizer design |
| Unknown narrowband random signal observed for only a short time | Low-order AR | Pole angles and radii encode peak frequency and bandwidth | High-resolution parametric PSD estimation |

Thus the main purpose of Section 5 is not merely to calculate a known PSD. It establishes a compact bridge in both directions:

$$
\boxed{
\text{finite model parameters}
\;\underset{\text{estimation from data}}{\overset{\text{signal generation}}{\longleftrightarrow}}\;
\text{autocorrelation and PSD}
}
$$

The three model classes correspond to different restrictions on the shaping filter:

- **AR:** $H(z)=1/A(z)$ — poles only; efficient for spectra dominated by sharp peaks;
- **MA:** $H(z)=B(z)$ — zeros only; efficient for finite correlation and spectral notches;
- **ARMA:** $H(z)=B(z)/A(z)$ — poles and zeros; the most flexible of the three at a given model order.

The following subsections derive how each model generates its PSD and autocorrelation. Later chapters address the inverse step: estimating these parameters from measured data.

---

**§5 Special Types of Random Processes**

- [5.1 ARMA (Autoregressive Moving-Average) Processes](#51-arma-autoregressive-moving-average-processes)
- <a href="#52-ar-autoregressive-processes" style="color: #a0a0a0;">5.2 AR (Autoregressive) Processes</a>
- <a href="#53-ma-moving-average-processes" style="color: #a0a0a0;">5.3 MA (Moving-Average) Processes</a>
- <a href="#54-interactive-comparison-of-ar-ma-and-arma-spectra" style="color: #a0a0a0;">5.4 Interactive Comparison of AR, MA, and ARMA Spectra</a>
- <a href="#55-arma-ar-ma-summary-and-comparison" style="color: #a0a0a0;">5.5 ARMA, AR, MA: Summary and Comparison</a>

---

## 5.1 ARMA (Autoregressive Moving-Average) Processes

### Definition

An **ARMA($p$, $q$) process** is generated by driving a **pole-zero filter** with white noise:

$$\boxed{x(n) + \sum_{k=1}^{p} a_k x(n-k) = w(n) + \sum_{k=1}^{q} b_k w(n-k)}$$

where $w(n) \sim \mathrm{WN}(0, \sigma_w^2)$. The transfer function is:

$$H(z) = \frac{B(z)}{A(z)} = \frac{1 + \sum_{k=1}^q b_k z^{-k}}{1 + \sum_{k=1}^p a_k z^{-k}} = \frac{B(z)}{A(z)}$$

For stability, all poles of $H(z)$ (roots of $A(z)$) must lie strictly inside the unit circle.

### Power Spectral Density

$$R_x(e^{j\omega}) = \sigma_w^2 \left\lvert\frac{B(e^{j\omega})}{A(e^{j\omega})}\right\rvert^2 = \sigma_w^2 \frac{\lvert B(e^{j\omega})\rvert^2}{\lvert A(e^{j\omega})\rvert^2}$$

### Yule-Walker Equations for ARMA

Let $b_0=1$, so that the ARMA difference equation can be written as

$$x(n)+\sum_{k=1}^{p}a_kx(n-k)=\sum_{j=0}^{q}b_jw(n-j).$$

Postmultiply both sides by $x^{\ast}(n-l)$ and take expectations. By linearity,

$$
E\!\left\lbrace x(n)x^{\ast}(n-l)\right\rbrace 
+\sum_{k=1}^{p}a_kE\!\left\lbrace x(n-k)x^{\ast}(n-l)\right\rbrace 
=\sum_{j=0}^{q}b_jE\!\left\lbrace w(n-j)x^{\ast}(n-l)\right\rbrace .
$$

Because $x(n)$ is WSS and the time separation between $x(n-k)$ and $x(n-l)$ is $l-k$,

$$E\!\left\lbrace x(n)x^{\ast}(n-l)\right\rbrace =r_x(l),$$

$$E\!\left\lbrace x(n-k)x^{\ast}(n-l)\right\rbrace =r_x(l-k).$$

Hence the correlation equation at an arbitrary lag is

$$
r_x(l)+\sum_{k=1}^{p}a_kr_x(l-k)
=\sum_{j=0}^{q}b_jr_{wx}(l-j),
\qquad
r_{wx}(l-j)\triangleq E\!\left\lbrace w(n-j)x^{\ast}(n-l)\right\rbrace .
$$

It remains to determine when the right-hand side is zero. For a causal, stable ARMA model, write the output in terms of its causal impulse response $h(m)$:

$$x(n-l)=\sum_{m=0}^{\infty}h(m)w(n-l-m).$$

Therefore, using $E\lbrace w(t)w^{\ast}(s)\rbrace =\sigma_w^2\delta(t-s)$,

$$
\begin{aligned}
E\!\left\lbrace w(n-j)x^{\ast}(n-l)\right\rbrace 
&=E\!\left\lbrace w(n-j)\sum_{m=0}^{\infty}h^{\ast}(m)w^{\ast}(n-l-m)\right\rbrace \\
&=\sum_{m=0}^{\infty}h^{\ast}(m)
E\!\left\lbrace w(n-j)w^{\ast}(n-l-m)\right\rbrace \\
&=\sigma_w^2\sum_{m=0}^{\infty}h^{\ast}(m)\delta(l+m-j).
\end{aligned}
$$

If $l>q$, then for every $j\in\lbrace 0,1,\ldots,q\rbrace $ we have $l>j$. Since $m\ge0$, the equality $l+m-j=0$ is impossible; consequently,

$$E\!\left\lbrace w(n-j)x^{\ast}(n-l)\right\rbrace =0,
\qquad j=0,1,\ldots,q,\quad l>q.$$

Thus every term on the moving-average side vanishes, leaving the homogeneous AR recursion

$$\boxed{r_x(l)+\sum_{k=1}^{p}a_kr_x(l-k)=0,\qquad l>q.}$$

Equivalently, $w(n-j)$ is a future innovation relative to $x(n-l)$ when $l>q$, so it is orthogonal to that past output sample. Notice that the condition is strictly $l>q$; at $l\le q$, some terms on the right-hand side generally remain nonzero.

This is a system of linear equations in the unknown AR coefficients $\lbrace a_k\rbrace$ that becomes exploitable for ARMA estimation (Chapter 4).

---

**§5 Special Types of Random Processes**

- <a href="#51-arma-autoregressive-moving-average-processes" style="color: #a0a0a0;">5.1 ARMA (Autoregressive Moving-Average) Processes</a>
- [5.2 AR (Autoregressive) Processes](#52-ar-autoregressive-processes)
- <a href="#53-ma-moving-average-processes" style="color: #a0a0a0;">5.3 MA (Moving-Average) Processes</a>
- <a href="#54-interactive-comparison-of-ar-ma-and-arma-spectra" style="color: #a0a0a0;">5.4 Interactive Comparison of AR, MA, and ARMA Spectra</a>
- <a href="#55-arma-ar-ma-summary-and-comparison" style="color: #a0a0a0;">5.5 ARMA, AR, MA: Summary and Comparison</a>

---

## 5.2 AR (Autoregressive) Processes

### Definition

An **AR($p$) process** is the special case $q=0$ of the ARMA model. When $q=0$, the moving-average polynomial is simply $B(z)=1$: the excitation contains only the current white-noise sample, while past output samples are fed back through the autoregressive coefficients:

$$\boxed{x(n) = -\sum_{k=1}^{p} a_k\, x(n-k) + w(n), \qquad w(n) \sim \mathrm{WN}(0, \sigma_w^2)}$$

To see why this is called an **all-pole model**, first move all terms involving $x(n)$ to the left:

$$x(n)+\sum_{k=1}^{p}a_kx(n-k)=w(n).$$

Taking the $z$-transform (with zero initial conditions) gives

$$X(z)+\sum_{k=1}^{p}a_kz^{-k}X(z)=W(z),$$

and hence

$$
\underbrace{\left(1+\sum_{k=1}^{p}a_kz^{-k}\right)}_{A(z)}X(z)=W(z).
$$

Thus $x(n)$ can be viewed as the output of an LTI shaping filter driven by white noise:

$$
X(z)=H(z)W(z),
\qquad
\boxed{H(z)\triangleq\frac{X(z)}{W(z)}=\frac{1}{A(z)}
=\frac{1}{1+\sum_{k=1}^{p}a_kz^{-k}}.}
$$

The transfer function has a constant numerator in $z^{-1}$ and therefore has no adjustable zeros with which to shape the spectrum; its frequency-selective behavior is determined entirely by the roots of the denominator $A(z)$, which are the **poles** of $H(z)$. This is the meaning of “all-pole.” (If the expression is rewritten as a ratio of polynomials in positive powers of $z$, algebraic zeros appear at the origin, but they do not provide independently adjustable spectral notches.) For a causal stable AR process, all poles must lie strictly inside the unit circle.

### Yule-Walker Equations for AR

Multiplying the AR equation by $x^{\ast}(n-l)$ and taking expectations:

$$r_x(l) + \sum_{k=1}^{p} a_k\, r_x(l-k) = \sigma_w^2\, \delta(l), \qquad l = 0, 1, \ldots, p$$

For $l > 0$, $\delta(l) = 0$, giving the **homogeneous Yule-Walker equations**:

$$r_x(l) = -\sum_{k=1}^{p} a_k\, r_x(l-k), \qquad l = 1, 2, \ldots, p$$

In matrix form (setting $l = 1, 2, \ldots, p$):

$$\begin{bmatrix} r_x(0) & r_x(1) & \cdots & r_x(p-1) \\ r_x(1) & r_x(0) & \cdots & r_x(p-2) \\ \vdots & \vdots & \ddots & \vdots \\ r_x(p-1) & r_x(p-2) & \cdots & r_x(0) \end{bmatrix} \begin{bmatrix} a_1 \\ a_2 \\ \vdots \\ a_p \end{bmatrix} = -\begin{bmatrix} r_x(1) \\ r_x(2) \\ \vdots \\ r_x(p) \end{bmatrix}$$

$$\boxed{\mathbf{R}_x \mathbf{a} = -\mathbf{r}_x}$$

This is the **Toeplitz linear system** that Levinson-Durbin solves efficiently in $O(p^2)$ (Chapter 3).

The driving noise variance is recovered from $l=0$:

$$\sigma_w^2 = r_x(0) + \sum_{k=1}^{p} a_k\, r_x(k) = r_x(0) + \mathbf{a}^T\mathbf{r}_x$$

### Power Spectral Density of AR($p$)

Since white noise has the flat PSD $R_w(e^{j\omega})=\sigma_w^2$ and the output of an LTI filter satisfies $R_x=\lvert H\rvert^2R_w$,

$$
R_x(e^{j\omega})
=\left\lvert H(e^{j\omega})\right\rvert^2R_w(e^{j\omega})
=\frac{1}{\lvert A(e^{j\omega})\rvert^2}\sigma_w^2.
$$

Therefore,

$$\boxed{R_x(e^{j\omega}) = \frac{\sigma_w^2}{\lvert A(e^{j\omega})\rvert^2} = \frac{\sigma_w^2}{\left\lvert1 + \sum_{k=1}^p a_k e^{-j\omega k}\right\rvert^2}}$$

The phrase “a spectral peak near a pole” refers to the pole's **angle** in the $z$-plane. If a pole is located at

$$z_i=r_i e^{j\omega_i}, \qquad r_i<1,$$

then evaluating the frequency response on the unit circle at $z=e^{j\omega}$ makes the denominator small when $\omega\approx\omega_i$. Consequently, $\lvert H(e^{j\omega})\rvert$ and $R_x(e^{j\omega})$ become large near $\omega_i$. The closer $r_i$ is to $1$, the smaller the minimum denominator and the sharper and higher the resonance peak (while $r_i<1$ is still required for stability).

This makes AR models excellent for processes with **sharp spectral peaks** (narrowband resonances), such as voiced speech, sonar echoes at discrete angles, or vibration resonance modes.

> **Key use case:** AR processes are the workhorse of **linear prediction** (Chapter 3). Because the Yule-Walker equations are Toeplitz, the AR coefficients can be estimated efficiently from the autocorrelation using the Levinson-Durbin algorithm. This will be the bridge between Chapter 2 (analysis) and Chapter 3 (prediction and estimation).

---

**§5 Special Types of Random Processes**

- <a href="#51-arma-autoregressive-moving-average-processes" style="color: #a0a0a0;">5.1 ARMA (Autoregressive Moving-Average) Processes</a>
- <a href="#52-ar-autoregressive-processes" style="color: #a0a0a0;">5.2 AR (Autoregressive) Processes</a>
- [5.3 MA (Moving-Average) Processes](#53-ma-moving-average-processes)
- <a href="#54-interactive-comparison-of-ar-ma-and-arma-spectra" style="color: #a0a0a0;">5.4 Interactive Comparison of AR, MA, and ARMA Spectra</a>
- <a href="#55-arma-ar-ma-summary-and-comparison" style="color: #a0a0a0;">5.5 ARMA, AR, MA: Summary and Comparison</a>

---

## 5.3 MA (Moving-Average) Processes

### Definition

An **MA($q$) process** is the special case $p=0$ of the ARMA model. With no autoregressive terms, the current output is a weighted sum of the current and previous $q$ white-noise samples:

$$\boxed{x(n) = w(n) + \sum_{k=1}^{q} b_k\, w(n-k) = B(z)\, w(n), \qquad w(n) \sim \mathrm{WN}(0, \sigma_w^2)}$$

More explicitly, define $b_0=1$. Then

$$x(n)=\sum_{k=0}^{q}b_kw(n-k).$$

Taking the $z$-transform gives

$$
X(z)=\left(\sum_{k=0}^{q}b_kz^{-k}\right)W(z)
=B(z)W(z),
$$

so the white-noise shaping filter is

$$
\boxed{H(z)\triangleq\frac{X(z)}{W(z)}=B(z)
=1+\sum_{k=1}^{q}b_kz^{-k}.}
$$

This explains both parts of the phrase **all-zero (FIR) model**:

- **FIR:** its impulse response is $h(k)=b_k$ for $0\le k\le q$ and zero otherwise, so it has finite duration $q+1$;
- **all-zero:** $H(z)$ has no feedback denominator other than $1$, hence no nontrivial poles. Its adjustable frequency-selective features are determined by the $q$ zeros of $B(z)$.

Thus an AR model shapes white noise through feedback poles, whereas an MA model shapes it through a finite feedforward combination and its zeros.

### Power Spectral Density of MA($q$)

Since $x(n)$ is white noise passed through $H(z)=B(z)$,

$$R_x(e^{j\omega})=\lvert H(e^{j\omega})\rvert^2R_w(e^{j\omega}),$$

and therefore

$$\boxed{R_x(e^{j\omega}) = \sigma_w^2\, \lvert B(e^{j\omega})\rvert^2 = \sigma_w^2 \left\lvert1 + \sum_{k=1}^{q} b_k e^{-j\omega k}\right\rvert^2.}$$

If a zero of $B(z)$ lies at $z_i=r_i e^{j\omega_i}$, then $\lvert B(e^{j\omega})\rvert$ becomes small near $\omega=\omega_i$. A zero on the unit circle produces an exact spectral null; a zero close to the unit circle produces a deep notch. This is why MA models are useful for spectra characterized by **notches**.

### Autocorrelation of MA($q$)

A crucial property: the autocorrelation of an MA($q$) process is **exactly zero for lags $\lvert l\rvert > q$**:

$$r_x(l) = \begin{cases} \sigma_w^2 \sum_{k=0}^{q-\lvert l\rvert} b_k b_{k+\lvert l\rvert}^{\ast} & \lvert l\rvert \le q \\ 0 & \lvert l\rvert > q \end{cases}$$

(where $b_0 = 1$). This **finite memory** property makes MA processes well-suited for modeling processes where sample-to-sample dependence dies out quickly.

### Why the MA Representation Is Not Unique

The PSD determines only the squared magnitude

$$R_x(e^{j\omega})=\sigma_w^2\lvert B(e^{j\omega})\rvert^2,$$

not the phase of $B(e^{j\omega})$. In particular, reflecting a zero across the unit circle changes the phase but, after rescaling the driving-noise variance, leaves the PSD unchanged. For one zero, the relevant identity is

$$
\left\lvert1-z_i e^{-j\omega}\right\rvert^2
=\lvert z_i\rvert^2
\left\lvert1-\frac{1}{z_i^{\ast}}e^{-j\omega}\right\rvert^2.
$$

Thus the zero $z_i$ and its conjugate reciprocal $1/z_i^{\ast}$ produce the same spectral shape, apart from the constant factor $\lvert z_i\rvert^2$, which can be absorbed into $\sigma_w^2$.

For example, consider the real MA(1) model

$$x(n)=w(n)-a\,w(n-1),$$

whose PSD is

$$R_x(e^{j\omega})=\sigma_w^2\lvert 1-ae^{-j\omega}\rvert^2.$$

For $a\ne0$,

$$
\sigma_w^2\lvert1-ae^{-j\omega}\rvert^2
=\underbrace{\sigma_w^2a^2}_{\widetilde{\sigma}_w^2}
\left\lvert1-\frac{1}{a}e^{-j\omega}\right\rvert^2.
$$

Therefore the two parameter sets

$$
(a,\sigma_w^2)
\qquad\text{and}\qquad
\left(\frac1a,\,a^2\sigma_w^2\right)
$$

generate exactly the same PSD and autocorrelation, even though one zero is at $a$ and the other is at $1/a$. Second-order statistics alone cannot distinguish these two filters.

For an MA($q$) polynomial, each zero not on the unit circle can similarly be assigned to either member of the pair $\lbrace z_i,1/z_i^{\ast}\rbrace $. In the generic unconstrained case of $q$ distinct zeros, this gives up to $2^q$ spectral factors (with conjugate-pair choices linked when real coefficients are required). Imposing the **minimum-phase** condition—choosing every zero strictly inside the unit circle—selects one canonical MA model, together with a positive normalization of the driving-noise variance. This zero-reflection ambiguity is the precise meaning of MA non-uniqueness.

---

**§5 Special Types of Random Processes**

- <a href="#51-arma-autoregressive-moving-average-processes" style="color: #a0a0a0;">5.1 ARMA (Autoregressive Moving-Average) Processes</a>
- <a href="#52-ar-autoregressive-processes" style="color: #a0a0a0;">5.2 AR (Autoregressive) Processes</a>
- <a href="#53-ma-moving-average-processes" style="color: #a0a0a0;">5.3 MA (Moving-Average) Processes</a>
- [5.4 Interactive Comparison of AR, MA, and ARMA Spectra](#54-interactive-comparison-of-ar-ma-and-arma-spectra)
- <a href="#55-arma-ar-ma-summary-and-comparison" style="color: #a0a0a0;">5.5 ARMA, AR, MA: Summary and Comparison</a>

---

## 5.4 Interactive Comparison of AR, MA, and ARMA Spectra

Having derived all three model classes, we can now compare their spectral behavior directly. The visualization below uses a conjugate pole pair and a conjugate zero pair so that all coefficients remain real. Adjust their radii and angles under the same white-noise excitation:

- **AR(2):** only the pole pair is present, producing a resonance peak near the pole angle;
- **MA(2):** only the zero pair is present, producing a spectral notch near the zero angle;
- **ARMA(2,2):** both pairs are present, so peaks and notches can be controlled independently.

<iframe src="./CourseADSP2026/Fig/Chapter_2/arma_spectrum_interactive.html" width="100%" height="1080" style="border:0; border-radius:12px;" title="Interactive comparison of AR, MA, and ARMA power spectra"></iframe>

> If the Markdown viewer blocks embedded HTML or JavaScript, open the [interactive AR/MA/ARMA spectrum explorer](./CourseADSP2026/Fig/Chapter_2/arma_spectrum_interactive.html) directly.

---

**§5 Special Types of Random Processes**

- <a href="#51-arma-autoregressive-moving-average-processes" style="color: #a0a0a0;">5.1 ARMA (Autoregressive Moving-Average) Processes</a>
- <a href="#52-ar-autoregressive-processes" style="color: #a0a0a0;">5.2 AR (Autoregressive) Processes</a>
- <a href="#53-ma-moving-average-processes" style="color: #a0a0a0;">5.3 MA (Moving-Average) Processes</a>
- <a href="#54-interactive-comparison-of-ar-ma-and-arma-spectra" style="color: #a0a0a0;">5.4 Interactive Comparison of AR, MA, and ARMA Spectra</a>
- [5.5 ARMA, AR, MA: Summary and Comparison](#55-arma-ar-ma-summary-and-comparison)

---

## 5.5 ARMA, AR, MA: Summary and Comparison

| Property | AR($p$) | MA($q$) | ARMA($p$,$q$) |
|----------|---------|---------|--------------|
| Transfer function $H(z)$ | $1/A(z)$ (all-pole) | $B(z)$ (all-zero) | $B(z)/A(z)$ |
| Poles | $p$ (inside unit circle) | None (0) | $p$ |
| Zeros | None (0) | $q$ | $q$ |
| Autocorrelation $r_x(l)$ | Infinite, exponentially decaying | **Exactly zero for $\lvert l\rvert>q$** | Infinite, decays to $0$ |
| PSD shape | Peaks (narrowband good) | Notches (wideband good) | Peaks and notches |
| Estimation via | Yule-Walker / Levinson (efficient) | Spectral factorization / Durbin | Iterative / MYWE |
| Universality | Can approximate any PSD with enough poles | Can approximate any PSD with enough zeros | Most general, fewest parameters needed |

---

### Answer to the Guiding Question

**Question.** An underwater-acoustics engineer wants compact generators for two measured signals. Dataset $a$ is low-frequency machinery noise from a distant vessel, whose successive hydrophone samples remain correlated for many lags; dataset $b$ is an active-sonar return formed by a direct echo plus one one-sample-delayed seabed echo. After removing their means, long-term measurements give $r_a(l)=4(0.6)^{\lvert l\rvert}$ and $r_b(0)=5$, $r_b(\pm1)=2$, $r_b(l)=0$ for $\lvert l\rvert>1$. Which first-order model—AR or MA—fits each signal? Calculate every model coefficient and driving-noise variance. Then calculate $R_a(e^{j0})$, $R_a(e^{j\pi})$, $R_b(e^{j0})$, and $R_b(e^{j\pi})$, and determine whether the MA echo coefficient is unique.

**Answer.**

For $r_a(l)$, the correlation extends to every lag and obeys $r_a(l)=0.6r_a(l-1)$ for $l\ge1$, the signature of AR(1). Thus

$$a(n)=0.6a(n-1)+w_a(n),\qquad \sigma_{w_a}^2=r_a(0)(1-0.6^2)=2.56,$$

and

$$R_a(e^{j\omega})=\frac{2.56}{\lvert1-0.6e^{-j\omega}\rvert^2}.$$

Therefore

$$R_a(e^{j0})=\frac{2.56}{(1-0.6)^2}=16,\qquad
R_a(e^{j\pi})=\frac{2.56}{(1+0.6)^2}=1.$$

Its pole near $z=1$ creates a low-frequency peak and infinite exponentially decaying memory.

For $r_b(l)$, exact truncation beyond lag one is the signature of MA(1). Let

$$b(n)=w_b(n)+c\,w_b(n-1),$$

where $w_b(n)$ is zero-mean white noise with

$$E\{w_b(n)w_b(n-k)\}=\sigma_{w_b}^2\delta(k).$$

The zero-lag autocorrelation is the variance of $b(n)$. Expanding it and using the fact that distinct white-noise samples are uncorrelated gives

$$
\begin{aligned}
r_b(0)
&=E\{b^2(n)\}\\
&=E\{[w_b(n)+cw_b(n-1)]^2\}\\
&=\sigma_{w_b}^2+c^2\sigma_{w_b}^2
=\sigma_{w_b}^2(1+c^2).
\end{aligned}
$$

Similarly, at lag one,

$$
\begin{aligned}
r_b(1)
&=E\{b(n)b(n-1)\}\\
&=E\{[w_b(n)+cw_b(n-1)]
\,[w_b(n-1)+cw_b(n-2)]\}\\
&=c\,E\{w_b^2(n-1)\}
=c\sigma_{w_b}^2,
\end{aligned}
$$

because all the other products involve white-noise samples at different time instants and therefore have zero expectation. For $|l|>1$, the two MA(1) outputs contain no common noise sample, so $r_b(l)=0$, consistent with the measured sequence. Matching the theoretical values above to the measured values $r_b(0)=5$ and $r_b(1)=2$ yields

$$\sigma_{w_b}^2(1+c^2)=5,\qquad \sigma_{w_b}^2c=2.$$

Eliminating $\sigma_{w_b}^2$ from these two equations gives $\sigma_{w_b}^2=2/c$ and hence

$$2c^2-5c+2=0,$$

so the same autocorrelation admits two parameterizations, $c=0.5$ and $c=2$. To decide which one is minimum phase, note that the MA(1) transfer function is

$$B(z)=1+cz^{-1},$$

whose zero satisfies $1+cz^{-1}=0$, i.e. $z=-c$. A causal FIR filter is minimum phase precisely when all its zeros lie strictly inside the unit circle. Thus minimum phase requires $|-c|=|c|<1$: the solution $c=0.5$ has its zero at $z=-0.5$ and is minimum phase, whereas $c=2$ has its zero at $z=-2$ and is not. Therefore the minimum-phase choice is $c=0.5$, for which

$$\sigma_{w_b}^2=4,\qquad R_b(e^{j\omega})=4\lvert1+0.5e^{-j\omega}\rvert^2=5+4\cos\omega.$$

Hence

$$R_b(e^{j0})=9,\qquad R_b(e^{j\pi})=1.$$

The alternative $c=2$, $\sigma_{w_b}^2=1$, has the reciprocal zero and produces the same PSD. Thus the MA echo coefficient is not unique unless minimum phase is imposed. **Numerically: dataset $a$ is AR(1) with coefficient $0.6$ and noise variance $2.56$; dataset $b$ is minimum-phase MA(1) with coefficient $0.5$ and noise variance $4$ (or equivalently coefficient $2$ and variance $1$); the four requested PSD values are $16$, $1$, $9$, and $1$.**

---

# §6 Covariance Diagonalization, Whitening, and Orthogonal Transforms

> 📖 Textbook §3.5 (Whitening and Innovations; KL Transform: §3.5.1, §3.5.3)

---

### Guiding Question

An autonomous underwater vehicle forms a side-scan-sonar image of the seafloor. Two adjacent zero-mean pixel residuals are collected as $\mathbf x=[x_1,x_2]^T$; because neighboring pixels insonify nearly the same seabed patch, their calibrated covariance is

$$\boldsymbol{\Sigma}_x=\begin{bmatrix}2&1\\1&2\end{bmatrix}.$$

Calculate an orthonormal transform that produces two uncorrelated coefficients, giving every transform entry and output variance numerically. If the storage budget permits retaining only one coefficient per pixel pair, identify it and calculate the resulting reconstruction MSE. Finally, calculate a whitening transform for the downstream seafloor-object classifier, with coefficients rounded to three decimals.

Correlation matrices and spectra describe dependence, but §1–§5 do not yet provide a coordinate system that removes that dependence or ranks directions by information-bearing variance.

---

### Why Does This Section Belong Here?

Sections 2–5 described a random process through its autocorrelation, covariance matrix, PSD, and linear signal model. All of those descriptions concern the same second-order dependence. For an $M$-sample observation vector

$$
\mathbf{x}(n)=[x(n),x(n-1),\ldots,x(n-M+1)]^T,
$$

that dependence is collected in the generally non-diagonal covariance matrix

$$
\boldsymbol{\Sigma}_x
=E\!\left\lbrace (\mathbf{x}-\boldsymbol{\mu}_x)
(\mathbf{x}-\boldsymbol{\mu}_x)^H\right\rbrace .
$$

A nonzero off-diagonal entry means that two coordinates contain overlapping statistical information. This creates three practical problems:

- storing or coding all coordinates wastes capacity when most signal energy lies in only a few statistical directions;
- estimation formulas couple all coordinates through a full covariance matrix rather than separate scalar variances;
- in adaptive filtering, a large covariance eigenvalue spread produces an elongated MSE surface and slows LMS convergence (Chapter 7).

Section 6 therefore asks a direct follow-up question:

$$
\boxed{
\text{Can we change coordinates so that correlated samples become uncorrelated components?}
}
$$

An orthogonal transform does not change the information or total energy; it only rotates the coordinate system. Choosing that rotation from the eigenvectors of $\boldsymbol{\Sigma}_x$ gives the **KL transform**, which diagonalizes the covariance. An additional variance normalization gives a **whitening transform**. The **DCT** then appears as a fixed, fast approximation to the KL basis for highly correlated AR(1)-like signals.

The logical connection to the surrounding sections is

$$
\boxed{
\begin{aligned}
&\text{§§2–5: describe correlation}
&&r_x(l),\ R_x(e^{j\omega}),\ \boldsymbol{\Sigma}_x,\ \text{AR/MA/ARMA}\\
&\text{§6: reorganize correlation}
&&\boldsymbol{\Sigma}_x\to\boldsymbol{\Lambda}_x\to\mathbf{I}\\
&\text{§7: estimate unknown quantities}
&&\boldsymbol{\theta}\ \text{from finite observations}
\end{aligned}}
$$

Here $\boldsymbol{\Sigma}_x\to\boldsymbol{\Lambda}_x$ denotes decorrelation by rotation, and $\boldsymbol{\Lambda}_x\to\mathbf I$ denotes variance normalization (whitening).

### Concrete Connection to the AR Models of §5

For the real-valued stationary AR(1) process

$$x(n)=a x(n-1)+w(n),\qquad \lvert a\rvert<1,$$

the covariance of an $M$-sample vector is

$$
\boldsymbol{\Sigma}_x
=\frac{\sigma_w^2}{1-a^2}
\begin{bmatrix}
1&a&a^2&\cdots&a^{M-1}\\
a&1&a&\cdots&a^{M-2}\\
a^2&a&1&\cdots&a^{M-3}\\
\vdots&\vdots&\vdots&\ddots&\vdots\\
a^{M-1}&a^{M-2}&a^{M-3}&\cdots&1
\end{bmatrix}.
$$

The entries $a^{\lvert i-j\rvert}$ now connect the AR model directly to transform design. When $a$ is close to $1$, nearby samples have similar values, so the off-diagonal entries of $\boldsymbol{\Sigma}_x$ are large. The sample coordinates are therefore strongly coupled rather than statistically separate.

To remove this coupling, diagonalize this particular covariance matrix:

$$
\boldsymbol{\Sigma}_x
=\mathbf Q_x\boldsymbol{\Lambda}_x\mathbf Q_x^H,
\qquad
\mathbf w=\mathbf Q_x^H\mathbf x,
\qquad
\boldsymbol{\Sigma}_w=\boldsymbol{\Lambda}_x.
$$

This is the **KL transform**. Its basis vectors are the columns of $\mathbf Q_x$, so they depend on $\boldsymbol{\Sigma}_x$ and hence on the AR parameter $a$. If the signal statistics change, the covariance must be estimated and its eigenvectors computed again.

For strongly correlated AR(1) data, however, these eigenvectors have smooth, oscillatory shapes that are closely approximated by sampled cosine functions. This suggests replacing the data-dependent matrix $\mathbf Q_x^H$ by a fixed orthogonal cosine-transform matrix. That fixed transform is the **discrete cosine transform (DCT)**. Thus the sequence of ideas is

$$
\boxed{
\text{AR(1) model}
\;\longrightarrow\;
\boldsymbol{\Sigma}_x
\;\longrightarrow\;
\text{exact KL eigenbasis}
\;\longrightarrow\;
\text{fixed DCT approximation}.
}
$$

The DCT is introduced here because it retains much of the KL transform's decorrelation and energy-compaction ability for correlated AR(1)-like signals, while avoiding covariance estimation and eigendecomposition.

---

**§6 Covariance Diagonalization, Whitening, and Orthogonal Transforms**

- [6.1 Hilbert Space and Orthogonal Transforms](#61-hilbert-space-and-orthogonal-transforms)
- <a href="#62-kl-transform-karhunen-loève-transform" style="color: #a0a0a0;">6.2 KL Transform (Karhunen-Loève Transform)</a>
- <a href="#63-discrete-cosine-transform-dct" style="color: #a0a0a0;">6.3 Discrete Cosine Transform (DCT)</a>

---

## 6.1 Hilbert Space and Orthogonal Transforms

### Hierarchy of Vector Spaces

Signal processing transforms live in a hierarchy of mathematical spaces:

$$\text{Linear vector space} \subset \text{Normed linear space} \subset \text{Inner product space} \subset \text{Hilbert space}$$

- **Linear vector space:** Closed under addition and scalar multiplication.
- **Normed space:** Equipped with a length (norm) $\lVert\mathbf{x}\rVert$.
- **Inner product space:** Equipped with an inner product $\langle \mathbf{x}, \mathbf{y}\rangle$ that induces a norm and notion of angle/orthogonality.
- **Hilbert space:** A complete inner product space — every Cauchy sequence converges within the space. The space $\ell^2$ of square-summable sequences and $L^2[-\pi, \pi]$ are Hilbert spaces.

The **Euclidean space** $\mathbb{R}^M$ (or $\mathbb{C}^M$) is the finite-dimensional special case. Every finite-dimensional inner product space is a Hilbert space.

### Orthogonal Transforms in Finite Dimensions

An **orthogonal (unitary) transform** $\mathbf{y} = \mathbf{A}\mathbf{x}$ satisfies $\mathbf{A}^H \mathbf{A} = \mathbf{I}$, which implies:
- **Parseval's theorem:** $\lVert\mathbf{y}\rVert^2 = \lVert\mathbf{x}\rVert^2$ — the $L^2$-norm (total energy) is preserved.
- **Unique invertibility:** $\mathbf{x} = \mathbf{A}^H \mathbf{y}$ — the inverse transform is $\mathbf{A}^H$.
- **Decorrelation potential:** The transform can diagonalize the covariance matrix when its rows are chosen as the eigenvectors of $\mathbf{R}_x$.

To see this, assume $\mathbf{x}$ is zero-mean (or replace it by $\mathbf{x}-E\lbrace \mathbf{x}\rbrace $), and let the covariance eigendecomposition be

$$
\mathbf{R}_x=\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^H,
$$

where the columns of $\mathbf{Q}$ are orthonormal eigenvectors and $\boldsymbol{\Lambda}$ is diagonal. Since this section defines the transform as $\mathbf{y}=\mathbf{A}\mathbf{x}$, choose

$$
\mathbf{A}=\mathbf{Q}^H.
$$

The covariance of the transformed vector is then

$$
\begin{aligned}
\mathbf{R}_y
&=E\!\left\lbrace \mathbf{y}\mathbf{y}^H\right\rbrace  \\
&=\mathbf{A}\mathbf{R}_x\mathbf{A}^H \\
&=\mathbf{Q}^H
  \left(\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^H\right)
  \mathbf{Q} \\
&=\boldsymbol{\Lambda}.
\end{aligned}
$$

Because $\boldsymbol{\Lambda}$ has zero off-diagonal entries, $E\lbrace y_i y_j^\ast\rbrace =0$ for $i\ne j$; hence the components of $\mathbf{y}$ are uncorrelated. Equivalently, one may define $\mathbf{y}=\mathbf{Q}^H\mathbf{x}$ and call $\mathbf{Q}$ the eigenvector matrix.

### Advantages of Orthogonal Transforms

1. **Energy preservation:** The total signal energy is the same in the original and transformed domain — no energy is created or destroyed by the transformation.
2. **Decorrelation:** The transformed components can be made uncorrelated (independent for Gaussian processes), simplifying analysis and processing.
3. **Optimal truncation:** Representing the signal using only the most energetically significant transformed components minimizes the mean-squared reconstruction error (the KL transform achieves this optimally).
4. **Fast algorithms:** Some special orthogonal transforms (DFT, DCT) have $O(N\log N)$ fast algorithms.

---

**§6 Covariance Diagonalization, Whitening, and Orthogonal Transforms**

- <a href="#61-hilbert-space-and-orthogonal-transforms" style="color: #a0a0a0;">6.1 Hilbert Space and Orthogonal Transforms</a>
- [6.2 KL Transform (Karhunen-Loève Transform)](#62-kl-transform-karhunen-loève-transform)
- <a href="#63-discrete-cosine-transform-dct" style="color: #a0a0a0;">6.3 Discrete Cosine Transform (DCT)</a>

---

## 6.2 KL Transform (Karhunen-Loève Transform)

### Motivation

Given a random vector $\mathbf{x}$ with covariance matrix $\boldsymbol{\Sigma}_x$, we seek a unitary transform $\mathbf{w} = \mathbf{A}^H \mathbf{x}$ such that the components of $\mathbf{w}$ are **mutually uncorrelated**. Uncorrelated components are much easier to process independently.

### Derivation: Diagonalizing the Covariance Matrix via Eigendecomposition

The covariance matrix $\boldsymbol{\Sigma}_x$ is Hermitian and non-negative definite, so it admits an eigendecomposition:

$$\boldsymbol{\Sigma}_x = \mathbf{Q}_x \boldsymbol{\Lambda}_x \mathbf{Q}_x^H$$

where $\mathbf{Q}_x = [\mathbf{q}_1, \ldots, \mathbf{q}_M]$ is the unitary eigenmatrix (columns are orthonormal eigenvectors) and $\boldsymbol{\Lambda}_x = \mathrm{diag}\lbrace \lambda_1, \ldots, \lambda_M\rbrace$ has real non-negative eigenvalues.

Choose the **KL transform matrix** $\mathbf{A} = \mathbf{Q}_x$, i.e., $\mathbf{w} = \mathbf{Q}_x^H (\mathbf{x} - \boldsymbol{\mu}_x)$. Then:

$$\boldsymbol{\Sigma}_w = E\lbrace \mathbf{w}\mathbf{w}^H\rbrace = \mathbf{Q}_x^H \boldsymbol{\Sigma}_x \mathbf{Q}_x = \boldsymbol{\Lambda}_x = \mathrm{diag}\lbrace \lambda_1, \ldots, \lambda_M\rbrace$$

The transformed vector $\mathbf{w}$ has:
- **Zero mean:** $E\lbrace \mathbf{w}\rbrace = \mathbf{0}$
- **Uncorrelated components:** $E\lbrace w_i w_j^{\ast}\rbrace = 0$ for $i \ne j$
- **Component variances equal to eigenvalues:** $E\lbrace \lvert w_i\rvert^2\rbrace = \lambda_i$

> ![Figure 6.1](./CourseADSP2026/Fig/Chapter_2/fig_6_1.png)
>
> *Figure 6.1 (Textbook Fig. 3.11, p. 126): Geometric interpretation of the KL (orthonormal) transformation in two dimensions. The original coordinate axes ($x_1$, $x_2$) are rotated to align with the eigenvectors $\mathbf{q}_1$, $\mathbf{q}_2$ of $\boldsymbol{\Sigma}_x$ (principal axes of the distribution). The elongated ellipse in the original frame becomes an axis-aligned ellipse in the $\mathbf{w}$-frame; the eigenvalues $\lambda_1 \ge \lambda_2$ give the variance along each principal axis.*

### Optimal Reduced-Basis Representation (PCA)

Suppose we approximate $\mathbf{x}$ using only the first $K < M$ basis vectors:

$$\hat{\mathbf{x}} = \boldsymbol{\mu}_x + \sum_{i=1}^{K} w_i \mathbf{q}_i, \qquad w_i = \mathbf{q}_i^H(\mathbf{x} - \boldsymbol{\mu}_x)$$

The resulting MSE is:

$$E_K = E\!\left\lbrace \lVert\mathbf{x} - \hat{\mathbf{x}}\rVert^2\right\rbrace = \sum_{i=K+1}^{M} \lambda_i$$

To minimize $E_K$, retain the $K$ eigenvectors with the **largest** eigenvalues $\lambda_1 \ge \lambda_2 \ge \cdots \ge \lambda_M$. This is **Principal Component Analysis (PCA)** — the KL transform is the optimal linear dimensionality reduction in the MSE sense.

> ![Figure 6.2](./CourseADSP2026/Fig/Chapter_2/fig_6_2.png)
>
> *Figure 6.2 (Textbook Fig. 3.13, p. 132): Signal compression using the DKLT. The transmitter applies the KL transform to $x(n)$, retains only the $K$ largest-energy components via a reduced-basis selection scheme, and transmits the coded signal $\hat{w}(n)$. The receiver reconstructs $\hat{x}(n)$ via the inverse DKLT. If $K \ll M$, significant compression is achieved with bounded MSE $= \sum_{i=K+1}^{M}\lambda_i$.*

### Properties of the KL Transform (Advantages and Disadvantages)

| **Advantages** | **Disadvantages** |
|---------------|-----------------|
| Provides optimal decorrelation of the random vector | No fixed basis — depends on the data statistics |
| Minimizes truncation MSE among all orthogonal transforms | Requires estimating the covariance matrix $\boldsymbol{\Sigma}_x$ from data |
| Concentrates energy into the fewest components (energy compaction) | No fast algorithm (requires $O(M^2)$ to $O(M^3)$ computation) |
| For Gaussian processes, also provides independence (not just uncorrelation) | Computationally expensive for large $M$ |

### Isotropic (Whitening) Transformation

An extension of the KL transform that normalizes all component variances to 1:

$$\mathbf{y} = \boldsymbol{\Lambda}_x^{-1/2} \mathbf{Q}_x^H (\mathbf{x} - \boldsymbol{\mu}_x)$$

The result: $\boldsymbol{\Sigma}_y = \mathbf{I}$ — all components have unit variance, are uncorrelated, and are isotropically distributed (hence the name). This transformation is also called **whitening**, because it transforms a colored random vector into an uncorrelated, unit-variance vector (analogous to white noise).

> ![Figure 6.3](./CourseADSP2026/Fig/Chapter_2/fig_6_3.png)
>
> *Figure 6.3 (Textbook Fig. 3.12, p. 127): Isotropic (whitening) transformation in two dimensions. After the KL rotation (Figure 6.1), an additional axis-scaling step $\boldsymbol{\Lambda}_x^{-1/2}$ normalizes the variance in each direction to 1. The resulting distribution becomes a circle — isotropic, invariant to any further rotation.*

---

**§6 Covariance Diagonalization, Whitening, and Orthogonal Transforms**

- <a href="#61-hilbert-space-and-orthogonal-transforms" style="color: #a0a0a0;">6.1 Hilbert Space and Orthogonal Transforms</a>
- <a href="#62-kl-transform-karhunen-loève-transform" style="color: #a0a0a0;">6.2 KL Transform (Karhunen-Loève Transform)</a>
- [6.3 Discrete Cosine Transform (DCT)](#63-discrete-cosine-transform-dct)

---

## 6.3 Discrete Cosine Transform (DCT)

### Motivation

The KL transform is optimal but data-dependent. An open question is: does any **fixed** (data-independent) orthogonal transform come close to the KL transform in terms of decorrelation performance?

The answer is yes — under a common signal model:

> **Theorem:** For a first-order AR process $x(n) = a\, x(n-1) + w(n)$ (Markov-1 process) with correlation coefficient $a \to 1$, the KL transform converges to the **DCT-II**.

Since natural signals (speech, images) are well-modeled as Markov-1 with $a$ close to 1, the DCT provides near-optimal decorrelation for these signals — and it has a fast $O(N\log N)$ algorithm.

### DCT-II Definition

The most widely used variant is **DCT-II** (used in JPEG, HEVC, MP3):

$$W(k) = \sqrt{\frac{2}{N}}\, c(k) \sum_{n=0}^{N-1} x(n)\cos\!\left(\frac{(2n+1)k\pi}{2N}\right), \quad k = 0, 1, \ldots, N-1$$

where $c(0) = 1/\sqrt{2}$, $c(k) = 1$ for $k \ge 1$.

**Matrix form:** $\mathbf{W} = \mathbf{C}_N \mathbf{x}$, where $\mathbf{C}_N$ is the $N\times N$ DCT matrix. The inverse DCT is $\mathbf{x} = \mathbf{C}_N^T \mathbf{W}$ (since $\mathbf{C}_N^T \mathbf{C}_N = \mathbf{I}$ — the DCT is an **orthogonal** transform over the reals).

### Four Variants of DCT

| Type | Defining property | Period 2N extension type |
|------|------------------|-----------------------|
| DCT-I | Even symmetry, includes both endpoints | Symmetric extension around both endpoints |
| DCT-II (most common) | Even symmetry, midpoint at half-sample | Symmetric extension, half-sample offset |
| DCT-III | Inverse of DCT-II | Mirror at half-sample (right side only) |
| DCT-IV | Even symmetry, half-sample offset on both ends | Symmetric, both half-sample offsets |

### Advantages over KL Transform

- **Fixed basis:** The cosine functions $\lbrace \cos((2n+1)k\pi/(2N))\rbrace$ do not depend on the signal statistics.
- **Real-valued:** Unlike the DFT (which uses complex exponentials), the DCT operates entirely in the real domain — more efficient for real signals.
- **Fast algorithm:** Can be computed as an $N$-point or $2N$-point FFT in $O(N\log N)$ time.
- **Near-optimal for correlated signals:** Within 1–2 dB of the optimal KL transform for typical image/audio signals.

**Relation to DFT:** DCT-II of $x(n)$ equals the real part of the DFT of a symmetrically extended version of $x(n)$. This connection enables fast computation via the FFT.

### Where These Ideas Reappear

- **Chapter 3 (linear prediction):** decorrelation and innovations separate predictable structure from new information;
- **Chapter 6 (Wiener estimation):** covariance eigenstructure determines which observation directions contain useful signal power;
- **Chapter 7 (adaptive filtering):** whitening or approximate decorrelation reduces eigenvalue spread, while transform-domain LMS uses a DFT, DCT, or related basis to accelerate convergence;
- **compression and denoising:** KL/PCA keeps high-variance components and discards low-energy components, while the DCT supplies a practical fixed transform.

There is also an important link to the next section. The optimal KL and whitening matrices depend on the unknown mean and covariance of the data. In practice these quantities must be inferred from finitely many observations. This leads naturally to §7: how estimators are constructed and how their bias, variance, MSE, and efficiency are evaluated.

---

### Answer to the Guiding Question

**Question.** An autonomous underwater vehicle forms a side-scan-sonar image of the seafloor. Two adjacent zero-mean pixel residuals are collected as $\mathbf x=[x_1,x_2]^T$; because neighboring pixels insonify nearly the same seabed patch, their calibrated covariance is

$$\boldsymbol{\Sigma}_x=\begin{bmatrix}2&1\\1&2\end{bmatrix}.$$

Calculate an orthonormal transform that produces two uncorrelated coefficients, giving every transform entry and output variance numerically. If the storage budget permits retaining only one coefficient per pixel pair, identify it and calculate the resulting reconstruction MSE. Finally, calculate a whitening transform for the downstream seafloor-object classifier, with coefficients rounded to three decimals.

**Answer.**

The covariance matrix has eigenpairs

$$\lambda_1=3,\quad \mathbf q_1=\frac{1}{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix};
\qquad
\lambda_2=1,\quad \mathbf q_2=\frac{1}{\sqrt2}\begin{bmatrix}1\\-1\end{bmatrix}.$$

With $\mathbf Q=[\mathbf q_1\ \mathbf q_2]$ and $\mathbf y=\mathbf Q^T\mathbf x$,

$$E\lbrace \mathbf y\mathbf y^T\rbrace =\mathbf Q^T\boldsymbol{\Sigma}_x\mathbf Q=\begin{bmatrix}3&0\\0&1\end{bmatrix}.$$

Numerically,

$$\mathbf Q^T\approx
\begin{bmatrix}
0.707&0.707\\
0.707&-0.707
\end{bmatrix}.$$

Thus $y_1=(x_1+x_2)/\sqrt2$ and $y_2=(x_1-x_2)/\sqrt2$ are uncorrelated, with variances $3$ and $1$. Keeping $y_1$ gives the optimal rank-one reconstruction $\hat{\mathbf x}=\mathbf q_1y_1$, whose total mean-square error equals the discarded eigenvalue, $1$.

Whitening additionally normalizes each KL coefficient:

$$\mathbf z=\boldsymbol{\Lambda}^{-1/2}\mathbf Q^T\mathbf x,\qquad
\boldsymbol{\Lambda}^{-1/2}=\begin{bmatrix}1/\sqrt3&0\\0&1\end{bmatrix}.$$

Thus

$$\mathbf z\approx
\begin{bmatrix}
0.408&0.408\\
0.707&-0.707
\end{bmatrix}\mathbf x,$$

and $E\lbrace \mathbf z\mathbf z^T\rbrace =\mathbf I$. **Numerically, the output variances are $(3,1)$; retain $y_1$; the reconstruction MSE is $1$; and the whitening rows are $(0.408,0.408)$ and $(0.707,-0.707)$.**

---

# §7 Basic Parametric Estimation Methods

> 📖 Textbook §3.6 (Principles of Estimation Theory, §3.6.1–§3.6.3); §8.1–§8.2 (Least-Squares)

---

### Guiding Question

Before deploying a hydrophone array, a laboratory estimates the constant electronic offset $\mu$ of one channel in a quiet tank. It collects $N=16$ independent readings $x(n)=\mu+w(n)$ with known noise variance $\sigma^2=4$. The first reading is $x(0)=3.0$, while the mean of all 16 readings is $\bar x=1.5$. Calculate the estimates produced by $\hat\mu_1=x(0)$ and $\hat\mu_2=\bar x$, state whether each is unbiased and consistent, and calculate both MSEs and the Cramér–Rao bound. What numerical estimates do least squares and maximum likelihood give? Finally, if previous hydrophones give the prior $\mu\sim\mathcal N(\mu_0=1,\tau^2=1)$, calculate the Bayesian MMSE/MAP estimate and posterior variance.

Earlier sections define the statistics we would like to know; this section supplies the principles for inferring unknown quantities from finite data and judging the quality of the result.

---

**§7 Basic Parametric Estimation Methods**

- [7.1 Performance of Estimators](#71-performance-of-estimators)
- <a href="#72-sample-estimates-of-random-signal-statistics-method-of-moments" style="color: #a0a0a0;">7.2 Sample Estimates of Random Signal Statistics (Method of Moments)</a>
- <a href="#73-least-squares-ls-estimation" style="color: #a0a0a0;">7.3 Least-Squares (LS) Estimation</a>
- <a href="#74-linear-minimum-mean-square-error-lmmse-estimation" style="color: #a0a0a0;">7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation</a>
- <a href="#75-maximum-likelihood-ml-estimation" style="color: #a0a0a0;">7.5 Maximum Likelihood (ML) Estimation</a>
- <a href="#76-bayesian-estimation-introduction" style="color: #a0a0a0;">7.6 Bayesian Estimation (Introduction)</a>
- <a href="#chapter-2-summary" style="color: #a0a0a0;">Chapter 2 Summary</a>

---

## 7.1 Performance of Estimators

### The Estimation Problem

Let $\boldsymbol{\theta} = [\theta_1, \ldots, \theta_P]^T$ be a vector of **unknown deterministic parameters**. We observe a vector $\mathbf{x} = [x(0), x(1), \ldots, x(N-1)]^T$ that depends statistically on $\boldsymbol{\theta}$. Our goal is to find a function $\hat{\boldsymbol{\theta}} = g(\mathbf{x})$ that estimates $\boldsymbol{\theta}$ as accurately as possible.

### Bias

$$b(\hat{\theta}_i) = E\lbrace \hat{\theta}_i\rbrace - \theta_i$$

An estimator is **unbiased** if $b(\hat{\theta}_i) = 0$ — on average, it hits the correct value. Otherwise it is **biased**. An estimator is **asymptotically unbiased** if $b(\hat{\theta}_i) \to 0$ as $N \to \infty$.

### Variance and MSE

$$\text{var}(\hat{\theta}_i) = E\lbrace \lvert\hat{\theta}_i - E\lbrace \hat{\theta}_i\rbrace\rvert^2\rbrace, \qquad \text{MSE}(\hat{\theta}_i) = E\lbrace \lvert\hat{\theta}_i - \theta_i\rvert^2\rbrace$$

$$\text{MSE} = \text{var}(\hat{\theta}_i) + b^2(\hat{\theta}_i)$$

A good estimator has small MSE — which requires both small bias and small variance. There is typically a **bias-variance tradeoff**: reducing one can increase the other.

### Cramér-Rao Lower Bound (CRLB)

A fundamental limit on how accurately any **unbiased** estimator can perform:

> **Theorem 2.2 (Cramér-Rao Inequality).** The variance of any unbiased estimator $\hat{\theta}_i$ is bounded below:
>
> $$\text{var}(\hat{\theta}_i) \ge [\mathbf{J}^{-1}(\boldsymbol{\theta})]_{ii}$$
>
> Here $\mathbf{x}=[x_1,\ldots,x_N]^T$ is the observed data vector, $\boldsymbol{\theta}=[\theta_1,\ldots,\theta_p]^T$ is the unknown deterministic parameter vector, and
>
> $$f_x(\mathbf{x};\boldsymbol{\theta})$$
>
> denotes the joint probability density function of $\mathbf{x}$ parameterized by $\boldsymbol{\theta}$ (or the joint probability mass function when the observations are discrete). Once the observed value $\mathbf{x}$ is fixed and the expression is viewed as a function of $\boldsymbol{\theta}$, it is the **likelihood function**; $\ln f_x(\mathbf{x};\boldsymbol{\theta})$ is the **log-likelihood**.
>
> The matrix $\mathbf{J}(\boldsymbol{\theta})$ is the **Fisher information matrix**, with elements
>
> $$J_{ij}(\boldsymbol{\theta}) = E\!\left\lbrace \frac{\partial \ln f_x(\mathbf{x};\boldsymbol{\theta})}{\partial \theta_i}\cdot\frac{\partial \ln f_x(\mathbf{x};\boldsymbol{\theta})}{\partial \theta_j}\right\rbrace = -E\!\left\lbrace \frac{\partial^2 \ln f_x(\mathbf{x};\boldsymbol{\theta})}{\partial \theta_i \partial \theta_j}\right\rbrace$$
>
> The expectation is taken over $\mathbf{x}\sim f_x(\mathbf{x};\boldsymbol{\theta})$, with $\boldsymbol{\theta}$ held fixed. The two expressions for $J_{ij}$ are equal under the usual regularity conditions that permit differentiation under the integral (or sum).

The CRLB gives a performance benchmark: if we can achieve $\text{var}(\hat{\theta}) = [\mathbf{J}^{-1}]_{ii}$, the estimator is **efficient** (achieves the MVUE — minimum variance unbiased estimator). In general, achieving the CRLB requires the score function to have a specific form related to the estimator.

### Consistency

Let $N$ denote the number of observations and let

$$
\hat{\theta}_N=\hat{\theta}_N(x_1,\ldots,x_N)
$$

denote the estimator constructed from the first $N$ observations. Thus, $N\to\infty$ means that the amount of available data grows; it does not mean that a signal index or the parameter $\theta$ tends to infinity.

The estimator sequence $\lbrace \hat{\theta}_N\rbrace $ is **consistent** for $\theta$ if it converges to $\theta$ in probability:

$$
\hat{\theta}_N\xrightarrow{p}\theta,
\qquad\text{that is,}\qquad
\lim_{N\to\infty}
P\!\left(\left\lvert\hat{\theta}_N-\theta\right\rvert>\varepsilon\right)=0
\quad\text{for every }\varepsilon>0.
$$

A stronger property is **mean-square consistency**:

$$
\lim_{N\to\infty}
E\!\left\lbrace \left\lvert\hat{\theta}_N-\theta\right\rvert^2\right\rbrace =0.
$$

Since

$$
E\!\left\lbrace \left\lvert\hat{\theta}_N-\theta\right\rvert^2\right\rbrace 
=\operatorname{var}(\hat{\theta}_N)
+\left(E\lbrace \hat{\theta}_N\rbrace -\theta\right)^2,
$$

mean-square consistency requires both the variance and the squared bias to approach zero. Mean-square consistency implies consistency in probability, but the converse does not hold in general.

---

**§7 Basic Parametric Estimation Methods**

- <a href="#71-performance-of-estimators" style="color: #a0a0a0;">7.1 Performance of Estimators</a>
- [7.2 Sample Estimates of Random Signal Statistics (Method of Moments)](#72-sample-estimates-of-random-signal-statistics-method-of-moments)
- <a href="#73-least-squares-ls-estimation" style="color: #a0a0a0;">7.3 Least-Squares (LS) Estimation</a>
- <a href="#74-linear-minimum-mean-square-error-lmmse-estimation" style="color: #a0a0a0;">7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation</a>
- <a href="#75-maximum-likelihood-ml-estimation" style="color: #a0a0a0;">7.5 Maximum Likelihood (ML) Estimation</a>
- <a href="#76-bayesian-estimation-introduction" style="color: #a0a0a0;">7.6 Bayesian Estimation (Introduction)</a>
- <a href="#chapter-2-summary" style="color: #a0a0a0;">Chapter 2 Summary</a>

---

## 7.2 Sample Estimates of Random Signal Statistics (Method of Moments)

### Sample Mean

Given $N$ samples $\lbrace x(0), x(1), \ldots, x(N-1)\rbrace$ of an ergodic WSS process:

$$\hat{\mu}_x = \frac{1}{N}\sum_{n=0}^{N-1} x(n)$$

This estimate has two key properties:

- **Unbiased:** $E\lbrace \hat{\mu}_x\rbrace = \mu_x$.
- **Consistent:** its variance satisfies $\operatorname{var}(\hat{\mu}_x)\to 0$ as $N\to\infty$, provided

$$\sum_{l=-\infty}^{\infty}\lvert\gamma_x(l)\rvert < \infty.$$

### Sample Autocorrelation — Biased Estimate

$$\hat{r}_x(l) = \frac{1}{N}\sum_{n=0}^{N-1-\lvert l\rvert} x(n+\lvert l\rvert)\, x^{\ast}(n), \qquad \lvert l\rvert \le N-1$$

The division by $N$ (not $N-\lvert l\rvert$) makes this a **biased** estimate:

$$E\lbrace \hat{r}_x(l)\rbrace = \frac{N - \lvert l\rvert}{N}\, r_x(l) \ne r_x(l)$$

But it is **asymptotically unbiased** as $N \to \infty$, and — more importantly — the resulting $N \times N$ estimated autocorrelation matrix $\hat{\mathbf{R}}_x$ is guaranteed to be **positive semi-definite** (nonnegative eigenvalues). This is crucial for stability in filter design.

### Sample Autocorrelation — Unbiased Estimate

$$\hat{r}_x^{(\text{unb})}(l) = \frac{1}{N-\lvert l\rvert}\sum_{n=0}^{N-1-\lvert l\rvert} x(n+\lvert l\rvert)\, x^{\ast}(n)$$

Here the “matrix” is the Toeplitz autocorrelation matrix formed from the estimated lags. For example, an AR model of order $p$ uses

$$
\hat{\mathbf R}_x=
\begin{bmatrix}
\hat r_x(0) & \hat r_x^\ast(1) & \cdots & \hat r_x^\ast(p-1)\\
\hat r_x(1) & \hat r_x(0)   & \cdots & \hat r_x^\ast(p-2)\\
\vdots      & \vdots        & \ddots & \vdots\\
\hat r_x(p-1)&\hat r_x(p-2)& \cdots & \hat r_x(0)
\end{bmatrix},
\qquad
[\hat{\mathbf R}_x]_{ij}=\hat r_x(i-j).
$$

A valid covariance matrix must be **positive semi-definite**, meaning

$$
\mathbf c^H\hat{\mathbf R}_x\mathbf c\ge 0
\qquad\text{for every vector }\mathbf c,
$$

or, equivalently, all its eigenvalues must be nonnegative. The lag-dependent normalization $1/(N-\lvert l\rvert)$ in the unbiased estimator can produce a sequence of estimated lags that does not satisfy this condition; the resulting Toeplitz matrix may have a negative eigenvalue and is then **indefinite**. Consequently, the Yule--Walker equations may produce an invalid or unstable AR model. The unbiased estimate also has high variance at large lags because only $N-\lvert l\rvert$ sample products are averaged.

**In practice:** The biased estimate is often preferred in linear prediction and AR modeling because its Toeplitz autocorrelation matrix is guaranteed to be positive semi-definite. It is positive definite when it is nonsingular.

---

**§7 Basic Parametric Estimation Methods**

- <a href="#71-performance-of-estimators" style="color: #a0a0a0;">7.1 Performance of Estimators</a>
- <a href="#72-sample-estimates-of-random-signal-statistics-method-of-moments" style="color: #a0a0a0;">7.2 Sample Estimates of Random Signal Statistics (Method of Moments)</a>
- [7.3 Least-Squares (LS) Estimation](#73-least-squares-ls-estimation)
- <a href="#74-linear-minimum-mean-square-error-lmmse-estimation" style="color: #a0a0a0;">7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation</a>
- <a href="#75-maximum-likelihood-ml-estimation" style="color: #a0a0a0;">7.5 Maximum Likelihood (ML) Estimation</a>
- <a href="#76-bayesian-estimation-introduction" style="color: #a0a0a0;">7.6 Bayesian Estimation (Introduction)</a>
- <a href="#chapter-2-summary" style="color: #a0a0a0;">Chapter 2 Summary</a>

---

## 7.3 Least-Squares (LS) Estimation

### Problem Setup

Let the observations follow the linear model:

$$\mathbf{x} = \mathbf{H}\boldsymbol{\theta} + \mathbf{e}$$

where $\mathbf{x} \in \mathbb{R}^N$ is observed, $\mathbf{H} \in \mathbb{R}^{N\times P}$ is the known **observation matrix** (or regressor matrix), $\boldsymbol{\theta} \in \mathbb{R}^P$ is the unknown parameter vector, and $\mathbf{e}$ is the error vector.

The **least-squares estimate** minimizes the sum of squared residuals:

$$J(\boldsymbol{\theta}) = \lVert\mathbf{x} - \mathbf{H}\boldsymbol{\theta}\rVert^2 = (\mathbf{x} - \mathbf{H}\boldsymbol{\theta})^T(\mathbf{x} - \mathbf{H}\boldsymbol{\theta})$$

### Normal Equations and LS Solution

Setting $\partial J/\partial \boldsymbol{\theta} = 0$:

$$\mathbf{H}^T\mathbf{H}\,\hat{\boldsymbol{\theta}}_{\mathrm{LS}} = \mathbf{H}^T \mathbf{x}$$

This is the **normal equation**. If $\mathbf{H}^T\mathbf{H}$ is invertible (i.e., $\mathbf{H}$ has full column rank: $\mathrm{rank}(\mathbf{H}) = P$), the unique LS solution is:

$$\boxed{\hat{\boldsymbol{\theta}}_{\mathrm{LS}} = (\mathbf{H}^T\mathbf{H})^{-1}\mathbf{H}^T\mathbf{x} = \mathbf{H}^\dagger \mathbf{x}}$$

where $\mathbf{H}^\dagger = (\mathbf{H}^T\mathbf{H})^{-1}\mathbf{H}^T$ is the **Moore-Penrose pseudo-inverse** of $\mathbf{H}$.

### Properties of the LS Estimate

1. **Unbiased:** $E\lbrace \hat{\boldsymbol{\theta}}_{\mathrm{LS}}\rbrace = \boldsymbol{\theta}$ (if errors have zero mean).
2. **Error covariance:** $\boldsymbol{\Sigma}_{\hat{\theta}} = E\lbrace (\hat{\boldsymbol{\theta}}-\boldsymbol{\theta})(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta})^T\rbrace = \sigma_e^2 (\mathbf{H}^T\mathbf{H})^{-1}$ (if errors are IID with variance $\sigma_e^2$).
3. **Gauss-Markov theorem:** Among all **linear unbiased** estimators, the LS estimate is the Best Linear Unbiased Estimator (BLUE) when errors are IID — it has the smallest variance for each parameter.
4. **Minimum achieved cost:** $J(\hat{\boldsymbol{\theta}}_{\mathrm{LS}}) = \lVert\mathbf{x}\rVert^2 - \mathbf{x}^T\mathbf{H}(\mathbf{H}^T\mathbf{H})^{-1}\mathbf{H}^T\mathbf{x}$.

### Weighted Least Squares (WLS)

If errors are not identically distributed (heteroscedastic), we can weight the residuals by the inverse of their variances. Let $\mathbf{W}$ be a positive definite **weighting matrix** (e.g., $\mathbf{W} = \sigma_e^{-2}\mathbf{I}$ for IID errors). The WLS estimate:

$$\hat{\boldsymbol{\theta}}_{\mathrm{WLS}} = (\mathbf{H}^T\mathbf{W}\mathbf{H})^{-1}\mathbf{H}^T\mathbf{W}\mathbf{x}$$

When $\mathbf{W} = \boldsymbol{\Sigma}_e^{-1}$ (inverse of the error covariance), the WLS estimate is the BLUE even for correlated, non-identically distributed errors.

---

**§7 Basic Parametric Estimation Methods**

- <a href="#71-performance-of-estimators" style="color: #a0a0a0;">7.1 Performance of Estimators</a>
- <a href="#72-sample-estimates-of-random-signal-statistics-method-of-moments" style="color: #a0a0a0;">7.2 Sample Estimates of Random Signal Statistics (Method of Moments)</a>
- <a href="#73-least-squares-ls-estimation" style="color: #a0a0a0;">7.3 Least-Squares (LS) Estimation</a>
- [7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation](#74-linear-minimum-mean-square-error-lmmse-estimation)
- <a href="#75-maximum-likelihood-ml-estimation" style="color: #a0a0a0;">7.5 Maximum Likelihood (ML) Estimation</a>
- <a href="#76-bayesian-estimation-introduction" style="color: #a0a0a0;">7.6 Bayesian Estimation (Introduction)</a>
- <a href="#chapter-2-summary" style="color: #a0a0a0;">Chapter 2 Summary</a>

---

## 7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation

### Orthogonality Principle

We seek the linear estimator $\hat{\boldsymbol{\theta}} = \mathbf{W}\mathbf{x} + \mathbf{b}$ that minimizes the mean-squared error $E\lbrace \lvert\hat{\theta}_i - \theta_i\rvert^2\rbrace$. The optimal estimator satisfies the **orthogonality principle**:

$$E\lbrace (\hat{\theta}_i - \theta_i)\, x^{\ast}(n)\rbrace = 0 \quad \text{for all } n$$

**Physical meaning:** The estimation error must be **uncorrelated with every observation** $x(n)$. If any observation were correlated with the error, we could improve the estimate by using that observation more aggressively. At the optimum, we have already extracted all the information that the observations carry.

For the scalar linear estimator $\hat\theta=\mathbf w^H\mathbf x$, this principle leads to the **Wiener--Hopf equation** (to be derived in detail in Chapter 6):

$$
\mathbf{R}_x\mathbf{w}_{\mathrm{opt}}=\mathbf{r}_{x\theta}.
$$

The two quantities in this equation are defined by

$$
\mathbf{R}_x = E\lbrace \mathbf{x}\mathbf{x}^H\rbrace,
\qquad
\mathbf{r}_{x\theta}=E\lbrace \mathbf{x}\theta^\ast\rbrace.
$$

Here:

- $\mathbf{R}_x$ is the autocorrelation matrix of the observation vector $\mathbf{x}$;
- $\mathbf{r}_{x\theta}$ is the cross-correlation vector between the observations $\mathbf{x}$ and the desired random variable $\theta$.

If $\mathbf{x}\in\mathbb C^N$, then $\mathbf{R}_x\in\mathbb C^{N\times N}$ and $\mathbf{r}_{x\theta}\in\mathbb C^N$, so both sides of the Wiener--Hopf equation are $N$-dimensional column vectors.

The LMMSE framework is the **bridge to Wiener filtering** (Chapter 6): when the parameter $\boldsymbol{\theta}$ is replaced by a random desired signal $d(n)$ and the observations are $\mathbf{x} = [x(n), x(n-1), \ldots]^T$, the LMMSE estimator becomes the FIR Wiener filter.

---

**§7 Basic Parametric Estimation Methods**

- <a href="#71-performance-of-estimators" style="color: #a0a0a0;">7.1 Performance of Estimators</a>
- <a href="#72-sample-estimates-of-random-signal-statistics-method-of-moments" style="color: #a0a0a0;">7.2 Sample Estimates of Random Signal Statistics (Method of Moments)</a>
- <a href="#73-least-squares-ls-estimation" style="color: #a0a0a0;">7.3 Least-Squares (LS) Estimation</a>
- <a href="#74-linear-minimum-mean-square-error-lmmse-estimation" style="color: #a0a0a0;">7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation</a>
- [7.5 Maximum Likelihood (ML) Estimation](#75-maximum-likelihood-ml-estimation)
- <a href="#76-bayesian-estimation-introduction" style="color: #a0a0a0;">7.6 Bayesian Estimation (Introduction)</a>
- <a href="#chapter-2-summary" style="color: #a0a0a0;">Chapter 2 Summary</a>

---

## 7.5 Maximum Likelihood (ML) Estimation

### Definition

The **likelihood function** $L(\boldsymbol{\theta}) = f_x(\mathbf{x}; \boldsymbol{\theta})$ is the PDF of the observations, viewed as a function of the unknown parameters $\boldsymbol{\theta}$ with $\mathbf{x}$ fixed at the observed values.

The **ML estimate** maximizes the likelihood over $\boldsymbol{\theta}$:

$$\boxed{\hat{\boldsymbol{\theta}}_{\mathrm{ML}} = \arg\max_{\boldsymbol{\theta}} L(\boldsymbol{\theta}) = \arg\max_{\boldsymbol{\theta}} \ln L(\boldsymbol{\theta})}$$

(The log-likelihood $\ln L$ is equivalent and usually more convenient.)

### Properties of ML Estimates

Under regularity conditions:
- **Consistency:** $\hat{\boldsymbol{\theta}}_{\mathrm{ML}} \to \boldsymbol{\theta}$ in probability as $N \to \infty$.
- **Asymptotic unbiasedness:** $E\lbrace \hat{\boldsymbol{\theta}}_{\mathrm{ML}}\rbrace \to \boldsymbol{\theta}$ as $N \to \infty$.
- **Asymptotic efficiency:** The ML estimate asymptotically achieves the CRLB — its covariance matrix approaches $\mathbf{J}^{-1}(\boldsymbol{\theta})$.
- **Asymptotic normality:** $\sqrt{N}(\hat{\boldsymbol{\theta}}_{\mathrm{ML}} - \boldsymbol{\theta}) \xrightarrow{D} \mathcal{N}(\mathbf{0}, \mathbf{J}^{-1}(\boldsymbol{\theta}))$.

### Example: ML Estimation of the Mean of a Gaussian Process

Let $\mathbf{x} = [x(0), \ldots, x(N-1)]^T$ be IID Gaussian with unknown mean $\mu$ and known variance $\sigma^2$. The log-likelihood is:

$$\ln L(\mu) = -\frac{N}{2}\ln(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{n=0}^{N-1}(x(n)-\mu)^2$$

Differentiating and setting to zero:

$$\frac{d\ln L}{d\mu} = \frac{1}{\sigma^2}\sum_{n=0}^{N-1}(x(n)-\mu) = 0 \implies \hat{\mu}_{\mathrm{ML}} = \frac{1}{N}\sum_{n=0}^{N-1} x(n)$$

The ML estimate of the mean is the **sample mean** — and one can verify that it achieves the CRLB $\sigma^2/N$.

### Application: Time-Delay Estimation via Generalized Cross-Correlation (GCC)

A classic application of ML estimation to signal processing: estimating the **time delay** $\Delta$ between two microphone signals $x_1(n) = s(n) + v_1(n)$ and $x_2(n) = s(n - \Delta) + v_2(n)$, where $s(n)$ is the source and $v_i(n)$ is noise. The ML-GCC estimator finds $\hat{\Delta}$ by locating the peak of the cross-correlation:

$$\hat{\Delta}_{\mathrm{GCC}} = \arg\max_\Delta\, \sum_l \hat{r}_{x_1 x_2}(l)\, \text{window}(l - \Delta)$$

The choice of window (PHAT, SCOT, Roth processor) prewhitens the cross-spectrum to improve peak sharpness in noisy environments.

---

**§7 Basic Parametric Estimation Methods**

- <a href="#71-performance-of-estimators" style="color: #a0a0a0;">7.1 Performance of Estimators</a>
- <a href="#72-sample-estimates-of-random-signal-statistics-method-of-moments" style="color: #a0a0a0;">7.2 Sample Estimates of Random Signal Statistics (Method of Moments)</a>
- <a href="#73-least-squares-ls-estimation" style="color: #a0a0a0;">7.3 Least-Squares (LS) Estimation</a>
- <a href="#74-linear-minimum-mean-square-error-lmmse-estimation" style="color: #a0a0a0;">7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation</a>
- <a href="#75-maximum-likelihood-ml-estimation" style="color: #a0a0a0;">7.5 Maximum Likelihood (ML) Estimation</a>
- [7.6 Bayesian Estimation (Introduction)](#76-bayesian-estimation-introduction)
- <a href="#chapter-2-summary" style="color: #a0a0a0;">Chapter 2 Summary</a>

---

## 7.6 Bayesian Estimation (Introduction)

In the **Bayesian framework**, the parameter $\boldsymbol{\theta}$ is treated as a **random variable** with a known **prior distribution** $f_\theta(\boldsymbol{\theta})$ that encodes any prior knowledge before observing $\mathbf{x}$. After observing $\mathbf{x}$, the **posterior distribution** is:

$$f_{\theta\mid x}(\boldsymbol{\theta}\mid\mathbf{x}) = \frac{f_x(\mathbf{x}\mid\boldsymbol{\theta})\, f_\theta(\boldsymbol{\theta})}{f_x(\mathbf{x})}$$

(Bayes' theorem). The form of the optimal Bayesian estimate depends on the **cost function** chosen.

**Quadratic cost:**

$$C(\hat{\theta}, \theta) = \lvert\hat{\theta} - \theta\rvert^2$$

The optimal estimate is the **MMSE** estimate (posterior mean):

$$\hat{\boldsymbol{\theta}}_{\mathrm{MMSE}} = E\lbrace \boldsymbol{\theta}\mid\mathbf{x}\rbrace$$

**Uniform (0-1) loss:**

$$C = \begin{cases} 0, & \lvert\hat{\theta}-\theta\rvert < \epsilon \\ 1, & \text{otherwise} \end{cases}$$

The optimal estimate is the **MAP** estimate (posterior mode):

$$\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\max_{\boldsymbol{\theta}} f_{\theta\mid x}(\boldsymbol{\theta}\mid\mathbf{x})$$

**Relationship to ML:** MAP reduces to ML when the prior $f_\theta(\boldsymbol{\theta})$ is **uniform** (no prior preference for any value of $\boldsymbol{\theta}$) — ML is a special case of MAP with an uninformative (flat) prior.

**LMMSE as linear Bayesian estimation:** When the prior is Gaussian and the likelihood is Gaussian, the MMSE estimate is linear in $\mathbf{x}$ and coincides with the LMMSE estimate. This provides the statistical justification for the Wiener filter (Chapter 6).

---

### Answer to the Guiding Question

**Question.** Before deploying a hydrophone array, a laboratory estimates the constant electronic offset $\mu$ of one channel in a quiet tank. It collects $N=16$ independent readings $x(n)=\mu+w(n)$ with known noise variance $\sigma^2=4$. The first reading is $x(0)=3.0$, while the mean of all 16 readings is $\bar x=1.5$. Calculate the estimates produced by $\hat\mu_1=x(0)$ and $\hat\mu_2=\bar x$, state whether each is unbiased and consistent, and calculate both MSEs and the Cramér–Rao bound. What numerical estimates do least squares and maximum likelihood give? Finally, if previous hydrophones give the prior $\mu\sim\mathcal N(\mu_0=1,\tau^2=1)$, calculate the Bayesian MMSE/MAP estimate and posterior variance.

**Answer.**

For the observed tank data, the two estimates are immediately

$$\hat\mu_1=x(0)=3.0,
\qquad
\hat\mu_2=\bar x=1.5.$$

Both estimators are unbiased because $E\lbrace x(n)\rbrace =\mu$. Their MSEs equal their variances:

$$\operatorname{MSE}(\hat\mu_1)=\sigma^2=4,$$

$$\operatorname{MSE}(\hat\mu_2)=\frac{\sigma^2}{N}=\frac{4}{16}=0.25.$$

Consistency is an asymptotic property: an estimator sequence $\hat\mu_N$ is consistent if, as the number of observations grows,

$$\hat\mu_N\xrightarrow{P}\mu,
\qquad\text{that is,}\qquad
P\bigl(|\hat\mu_N-\mu|>\epsilon\bigr)\to0
\quad\text{for every }\epsilon>0.$$

For the first estimator, increasing $N$ does not change the estimate because it always uses only the first observation:

$$\hat\mu_{1,N}=x(0)=\mu+w(0),\qquad
\hat\mu_{1,N}-\mu=w(0).$$

Hence its error distribution is independent of $N$. In particular, its variance and MSE remain $\sigma^2=4$ rather than tending to zero; more directly, for any threshold $\epsilon$ for which $P(|w(0)|>\epsilon)>0$,

$$P\bigl(|\hat\mu_{1,N}-\mu|>\epsilon\bigr)
=P(|w(0)|>\epsilon)$$

is a positive constant and cannot converge to zero. Therefore $\hat\mu_1$ is not consistent, even though it is unbiased.

By contrast, $\hat\mu_{2,N}=N^{-1}\sum_{n=0}^{N-1}x(n)$ uses all $N$ independent observations. It is unbiased and

$$\operatorname{MSE}(\hat\mu_{2,N})
=\operatorname{var}(\hat\mu_{2,N})
=\frac{\sigma^2}{N}\longrightarrow0.$$

Chebyshev's inequality then gives

$$P\bigl(|\hat\mu_{2,N}-\mu|>\epsilon\bigr)
\leq\frac{\sigma^2}{N\epsilon^2}\longrightarrow0,$$

so $\hat\mu_2$ is consistent. Thus the preceding MSE calculations are not isolated numerical results: their behavior as $N\to\infty$ establishes the consistency comparison.

To calculate the Fisher information, use the Gaussian observation model assumed here:

$$x(n)=\mu+w(n),\qquad
w(n)\overset{\mathrm{i.i.d.}}{\sim}\mathcal N(0,\sigma^2),$$

so each observation satisfies $x(n)\sim\mathcal N(\mu,\sigma^2)$. Because the $N$ observations are independent, their joint likelihood is the product of their individual densities:

$$
L(\mu;\mathbf x)
=\prod_{n=0}^{N-1}\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\!\left[-\frac{(x(n)-\mu)^2}{2\sigma^2}\right].
$$

Taking the logarithm converts the product into a sum:

$$
\ell(\mu)
=\log L(\mu;\mathbf x)
=-\frac{N}{2}\log(2\pi\sigma^2)
-\frac{1}{2\sigma^2}\sum_{n=0}^{N-1}(x(n)-\mu)^2.
$$

Its first derivative, called the score, is

$$
\frac{\partial\ell(\mu)}{\partial\mu}
=\frac{1}{\sigma^2}\sum_{n=0}^{N-1}[x(n)-\mu],
$$

and its second derivative is

$$
\frac{\partial^2\ell(\mu)}{\partial\mu^2}
=-\frac{N}{\sigma^2}.
$$

Using the negative-expected-Hessian definition of Fisher information gives

$$
\begin{aligned}
J(\mu)
&=-E\!\left\{\frac{\partial^2\ell(\mu)}{\partial\mu^2}\right\}\\
&=-E\!\left\{-\frac{N}{\sigma^2}\right\}
=\frac{N}{\sigma^2}.
\end{aligned}
$$

Equivalently, one Gaussian observation provides information $1/\sigma^2$, and independence makes information additive, so $N$ observations provide $N/\sigma^2$. For the given values $N=16$ and $\sigma^2=4$,

$$J(\mu)=\frac{N}{\sigma^2}=\frac{16}{4}=4,$$

so the Cramér–Rao lower bound is

$$\operatorname{var}(\hat\mu)\ge\frac{1}{J(\mu)}=0.25.$$

The sample mean $\bar x=N^{-1}\sum_{n=0}^{N-1}x(n)$ is unbiased, and independence gives

$$
\begin{aligned}
\operatorname{var}(\bar x)
&=\operatorname{var}\!\left(\frac{1}{N}\sum_{n=0}^{N-1}x(n)\right)\\
&=\frac{1}{N^2}\sum_{n=0}^{N-1}\operatorname{var}(x(n))\\
&=\frac{1}{N^2}N\sigma^2
=\frac{\sigma^2}{N}
=\frac{4}{16}=0.25.
\end{aligned}
$$

This variance equals the Cramér--Rao lower bound $1/J(\mu)=0.25$. Therefore the sample mean **attains the bound** and is an efficient unbiased estimator in this Gaussian model.

For least squares, the prediction supplied by the constant-mean model is $\mu$ for every observation. Hence the residual sum of squares is

$$S(\mu)=\sum_{n=0}^{N-1}[x(n)-\mu]^2.$$

Differentiate with respect to $\mu$ and set the derivative to zero:

$$
\frac{dS(\mu)}{d\mu}
=-2\sum_{n=0}^{N-1}[x(n)-\mu]=0.
$$

It follows that

$$
\sum_{n=0}^{N-1}x(n)-N\hat\mu_{\mathrm{LS}}=0
\quad\Longrightarrow\quad
\hat\mu_{\mathrm{LS}}
=\frac{1}{N}\sum_{n=0}^{N-1}x(n)=\bar x.
$$

Moreover, $d^2S/d\mu^2=2N>0$, so this stationary point is the unique minimum.

For maximum likelihood, the Gaussian log-likelihood derived above is

$$
\ell(\mu)
=-\frac{N}{2}\log(2\pi\sigma^2)
-\frac{1}{2\sigma^2}\sum_{n=0}^{N-1}[x(n)-\mu]^2.
$$

The first term does not depend on $\mu$, and the coefficient $-1/(2\sigma^2)$ is negative. Consequently, maximizing $\ell(\mu)$ is exactly equivalent to minimizing the same residual sum $S(\mu)$. Alternatively, setting the score to zero gives

$$
\frac{\partial\ell}{\partial\mu}
=\frac{1}{\sigma^2}\sum_{n=0}^{N-1}[x(n)-\mu]=0
\quad\Longrightarrow\quad
\hat\mu_{\mathrm{ML}}=\bar x.
$$

Thus LS and Gaussian ML coincide for this model. Since the observed sample mean is $\bar x=1.5$,

$$\boxed{\hat\mu_{\mathrm{LS}}=\hat\mu_{\mathrm{ML}}=\bar x=1.5.}$$

Now incorporate the prior information

$$\mu\sim\mathcal N(\mu_0,\tau^2),
\qquad \mu_0=1,\quad \tau^2=1.$$

Because the observations are conditionally independent Gaussian variables, their sample mean satisfies

$$\bar x\mid\mu\sim\mathcal N\!\left(\mu,\frac{\sigma^2}{N}\right).$$

Thus the complete data can be summarized, for estimating $\mu$, by the observed value $\bar x=1.5$. The likelihood contribution has variance $\sigma^2/N=4/16=0.25$. It is convenient to express uncertainty using **precision**, the reciprocal of variance:

$$\underbrace{\frac{1}{\sigma^2/N}}_{\text{data precision}}
=\frac{N}{\sigma^2}=4,
\qquad
\underbrace{\frac{1}{\tau^2}}_{\text{prior precision}}=1.$$

Bayes' rule gives the posterior density, up to a normalization constant, as

$$
\begin{aligned}
p(\mu\mid\mathbf x)
&\propto p(\mathbf x\mid\mu)p(\mu)\\
&\propto
\exp\!\left[-\frac{N}{2\sigma^2}(\mu-\bar x)^2\right]
\exp\!\left[-\frac{1}{2\tau^2}(\mu-\mu_0)^2\right].
\end{aligned}
$$

Combining the two exponents and collecting the terms involving $\mu$ gives

$$
p(\mu\mid\mathbf x)
\propto\exp\!\left\{-\frac12
\left[
\left(\frac{N}{\sigma^2}+\frac{1}{\tau^2}\right)\mu^2
-2\left(\frac{N}{\sigma^2}\bar x+
\frac{1}{\tau^2}\mu_0\right)\mu
\right]\right\}.
$$

Completing the square shows that this is a Gaussian posterior,

$$\mu\mid\mathbf x\sim
\mathcal N(\mu_{\mathrm{post}},\sigma_{\mathrm{post}}^2),$$

whose precision is the sum of the data and prior precisions:

$$
\frac{1}{\sigma_{\mathrm{post}}^2}
=\frac{N}{\sigma^2}+\frac{1}{\tau^2}.
$$

Therefore

$$
\sigma_{\mu\mid x}^2
=\sigma_{\mathrm{post}}^2
=\frac{1}{N/\sigma^2+1/\tau^2}
=\frac{1}{4+1}=0.2.
$$

The posterior mean is the precision-weighted average of the data estimate $\bar x$ and the prior mean $\mu_0$:

$$
\begin{aligned}
\mu_{\mathrm{post}}
&=\frac{(N/\sigma^2)\bar x+(1/\tau^2)\mu_0}
{N/\sigma^2+1/\tau^2}\\
&=\frac{4(1.5)+1(1)}{4+1}
=\frac75=1.4.
\end{aligned}
$$

This weighting has a direct interpretation: the data are four times as precise as the prior, so the posterior mean gives weight $4/5$ to $1.5$ and weight $1/5$ to $1$.

Under squared-error loss, the Bayesian MMSE estimator is the posterior mean. The MAP estimator is the posterior mode. Since a Gaussian density is symmetric and has its mean and mode at the same point, the two estimators coincide here:

$$\boxed{\hat\mu_{\mathrm{MMSE}}=\hat\mu_{\mathrm{MAP}}
=\mu_{\mathrm{post}}=1.4.}$$

**Numerically: the two raw estimates are $3.0$ and $1.5$; their MSEs are $4$ and $0.25$; the CRLB is $0.25$; LS and ML give $1.5$; Bayesian MMSE/MAP gives $1.4$ with posterior variance $0.2$.**

---

**§7 Basic Parametric Estimation Methods**

- <a href="#71-performance-of-estimators" style="color: #a0a0a0;">7.1 Performance of Estimators</a>
- <a href="#72-sample-estimates-of-random-signal-statistics-method-of-moments" style="color: #a0a0a0;">7.2 Sample Estimates of Random Signal Statistics (Method of Moments)</a>
- <a href="#73-least-squares-ls-estimation" style="color: #a0a0a0;">7.3 Least-Squares (LS) Estimation</a>
- <a href="#74-linear-minimum-mean-square-error-lmmse-estimation" style="color: #a0a0a0;">7.4 Linear Minimum Mean-Square-Error (LMMSE) Estimation</a>
- <a href="#75-maximum-likelihood-ml-estimation" style="color: #a0a0a0;">7.5 Maximum Likelihood (ML) Estimation</a>
- <a href="#76-bayesian-estimation-introduction" style="color: #a0a0a0;">7.6 Bayesian Estimation (Introduction)</a>
- [Chapter 2 Summary](#chapter-2-summary)

---

## Chapter 2 Summary

| Concept | Key Result | Application in Later Chapters |
|---------|-----------|------------------------------|
| Random variable | Characterized by CDF/PDF; mean $\mu_x$, variance $\sigma_x^2$ | Foundation for all stochastic signal processing |
| WSS process | $r_x(n_1,n_2) = r_x(l)$ (lag only); Hermitian Toeplitz $\mathbf{R}_x$ | Wiener filter (Ch. 6), Kalman filter (Ch. 6) |
| Wiener-Khinchin | $R_x(e^{j\omega}) = \mathcal{F}\lbrace r_x(l)\rbrace$, $R_x(e^{j\omega}) \ge 0$ | Spectral estimation (Ch. 5) |
| White noise | $r_w(l) = \sigma_w^2\delta(l)$; flat PSD $R_w = \sigma_w^2$ | Driving noise for all linear models |
| Random through filter | $R_y(e^{j\omega}) = \lvert H(e^{j\omega})\rvert^2 R_x(e^{j\omega})$ | Spectrum shaping, channel modeling |
| Spectral factorization | $R_x(z) = \sigma_0^2 H_+(z) H_+^{\ast}(1/z^{\ast})$ | Innovations, Wiener filter design (Ch. 6) |
| AR($p$) process | $x(n) = -\sum a_k x(n-k) + w(n)$; Yule-Walker $\mathbf{R}_x\mathbf{a} = -\mathbf{r}_x$ | AR spectrum estimation (Ch. 4–5), linear prediction (Ch. 3) |
| MA($q$) process | $x(n) = B(z)w(n)$; $r_x(l) = 0$ for $\lvert l\rvert>q$ | Noise modeling, MA spectrum (Ch. 4) |
| ARMA($p$,$q$) process | $B(z)/A(z)$ model; modified Yule-Walker | General spectral modeling (Ch. 4) |
| Harmonic process | Line spectrum; $r_x(l) = \sum A_k^2\cos\omega_k l$ | Frequency estimation (Ch. 5) |
| KL transform (DKLT) | $\mathbf{w} = \mathbf{Q}_x^H\mathbf{x}$; decorrelates; optimal MSE truncation | Dimensionality reduction; DCT approximation |
| DCT-II | Fixed cosine basis; near-optimal for Markov-1; fast FFT-based algorithm | Image/speech coding; transform-domain adaptive filtering (Ch. 7) |
| Ergodicity | Time averages = ensemble averages | Justifies using sample statistics in practice |
| CRLB | $\text{var}(\hat{\theta}) \ge [J^{-1}(\theta)]_{ii}$ | Performance benchmark for any estimator |
| LS estimation | $\hat{\boldsymbol{\theta}} = (\mathbf{H}^T\mathbf{H})^{-1}\mathbf{H}^T\mathbf{x}$; BLUE when errors IID | Linear prediction equations (Ch. 3), adaptive filters (Ch. 7) |
| ML estimation | Asymptotically efficient, achieves CRLB | Optimal spectral estimation algorithms (Ch. 5) |
| LMMSE / Orthogonality principle | Error $\perp$ observations | Wiener filter (Ch. 6); motivates adaptive filter cost functions (Ch. 7) |

### Looking Ahead

This chapter established the **stochastic signal analysis foundation** for the rest of the course. The key tools we built are:

1. **The Hermitian Toeplitz autocorrelation matrix** $\mathbf{R}_x$ — its structure enables the efficient Levinson-Durbin algorithm (Chapter 3).
2. **The Yule-Walker equations for AR processes** — the bridge between autocorrelation and linear prediction (Chapter 3).
3. **The Wiener-Khinchin theorem** — the foundation for spectral estimation (Chapter 5).
4. **The LMMSE / orthogonality principle** — the foundation for Wiener filtering (Chapter 6) and adaptive filtering (Chapter 7).
5. **Spectral factorization** — essential for Wiener filter design (Chapter 6) and understanding the innovations process.

---

*End of Chapter 2*
