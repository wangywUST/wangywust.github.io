## Chapter 1: Discrete-Time Signal Processing — Undergraduate DSP Review

> 📖 Textbook: Manolakis, Ingle, Kogon — *Statistical and Adaptive Signal Processing*, Artech House, 2005
>
> Chapters covered: Ch. 1 (Introduction) + Ch. 2 (Fundamentals of Discrete-Time Signal Processing)

## Table of Contents

- [Notation and Variable Definitions](#notation-and-variable-definitions)
  - [Time, Frequency, and Index Variables](#time-frequency-and-index-variables)
    - [How to Interpret `rad/sample`?](#how-to-interpret-radsample)
  - [Signals and Sequences](#signals-and-sequences)
  - [Transforms and Spectral Functions](#transforms-and-spectral-functions)
  - [Laplace and z-Domain Variables](#laplace-and-z-domain-variables)
  - [LTI System and Filter Parameters](#lti-system-and-filter-parameters)
  - [Allpass, Minimum-Phase, and Spectral Factorization](#allpass-minimum-phase-and-spectral-factorization)
  - [Multipath Propagation Model](#multipath-propagation-model)
- [Part I: Digital Signals and DSP Overview](#part-i-digital-signals-and-dsp-overview)
  - [1.1 Basic Types and Examples of Digital Signals](#11-basic-types-and-examples-of-digital-signals)
    - [1.1.1 Speech Signals](#111-speech-signals)
    - [1.1.2 Image Signals](#112-image-signals)
    - [1.1.3 Video Signals](#113-video-signals)
    - [1.1.4 Underwater Acoustic Signals](#114-underwater-acoustic-signals)
    - [1.1.5 Active Sonar Pulses](#115-active-sonar-pulses)
  - [1.2 Applications of Digital Signal Processing](#12-applications-of-digital-signal-processing)
  - [1.3 General Digital Signal Processing System](#13-general-digital-signal-processing-system)
    - [1.3.1 System Pipeline](#131-system-pipeline)
    - [1.3.2 Sampling Theorem and Bandlimited Condition](#132-sampling-theorem-and-bandlimited-condition)
    - [1.3.3 Bandpass Signals and the Bandpass Sampling Theorem](#133-bandpass-signals-and-the-bandpass-sampling-theorem)
    - [1.3.4 Spectral Translation: Up-Conversion and the Apparent Doubling of Bandwidth](#134-spectral-translation-up-conversion-and-the-apparent-doubling-of-bandwidth)
  - [1.4 Elementary Sequences (Fundamental Building Blocks)](#14-elementary-sequences-fundamental-building-blocks)
    - [1.4.1 Unit Impulse $\delta(n)$](#141-unit-impulse-deltan)
    - [1.4.2 Unit Step $u(n)$](#142-unit-step-un)
    - [1.4.3 Real Exponential Sequence $\alpha^n u(n)$](#143-real-exponential-sequence-alphan-un)
    - [1.4.4 Complex Exponential Sequence $e^{j\omega_0 n}$](#144-complex-exponential-sequence-ejomega_0-n)
    - [1.4.5 From Impulses to Convolution: LTI Systems, Causality, and Stability](#145-from-impulses-to-convolution-lti-systems-causality-and-stability)
    - [1.4.6 Multipath Propagation as a Convolution](#146-multipath-propagation-as-a-convolution)
      - [How to Interpret a Multipath Channel Tap?](#how-to-interpret-a-multipath-channel-tap)
    - [1.4.7 Extension: From Physical Paths to Taps](#147-extension-from-physical-paths-to-taps)
  - [1.5 The Two Fundamental Problems of DSP](#15-the-two-fundamental-problems-of-dsp)
- [Part II: Transforms for Discrete-Time Signals](#part-ii-transforms-for-discrete-time-signals)
  - [2.1 Discrete-Time Fourier Transform (DTFT)](#21-discrete-time-fourier-transform-dtft)
    - [2.1.1 Definition and Physical Meaning](#211-definition-and-physical-meaning)
    - [2.1.2 Main Properties of the DTFT](#212-main-properties-of-the-dtft)
  - [2.2 z-Transform](#22-z-transform)
    - [2.2.1 Definition and Region of Convergence](#221-definition-and-region-of-convergence)
    - [2.2.2 Main Properties of the z-Transform](#222-main-properties-of-the-z-transform)
    - [2.2.3 Common z-Transform Pairs](#223-common-z-transform-pairs)
    - [2.2.4 Relationship Between the z-Transform and the Laplace Transform](#224-relationship-between-the-z-transform-and-the-laplace-transform)
  - [2.3 Discrete Fourier Transform (DFT)](#23-discrete-fourier-transform-dft)
    - [2.3.1 From DTFT to DFT: Uniform Frequency Sampling](#231-from-dtft-to-dft-uniform-frequency-sampling)
    - [2.3.2 Relationship Between DFT and DFS (Discrete Fourier Series)](#232-relationship-between-dft-and-dfs-discrete-fourier-series)
      - [Step 1 — The DFS: transform for periodic sequences](#step-1--the-dfs-transform-for-periodic-sequences)
      - [Step 2 — Periodic extension of a finite-length sequence](#step-2--periodic-extension-of-a-finite-length-sequence)
      - [Step 3 — DFT equals one period of the DFS](#step-3--dft-equals-one-period-of-the-dfs)
      - [Summary: DFT vs. DFS at a glance](#summary-dft-vs-dfs-at-a-glance)
      - [When Does Time-Domain Aliasing Occur?](#when-does-time-domain-aliasing-occur)
      - [Numerical Example: What Goes Wrong When $N$ Is Too Small?](#numerical-example-what-goes-wrong-when-n-is-too-small)
    - [2.3.3 Main Properties and Uses of the DFT](#233-main-properties-and-uses-of-the-dft)
  - [2.4 Fast Fourier Transform (FFT)](#24-fast-fourier-transform-fft)
    - [2.4.4 Divide-and-Conquer Strategy and Twiddle Factor Properties](#244-divide-and-conquer-strategy-and-twiddle-factor-properties)
    - [2.4.5 Radix-2 DIT and DIF FFT](#245-radix-2-dit-and-dif-fft)
      - [Decimation-in-Time (DIT) FFT](#decimation-in-time-dit-fft)
      - [Decimation-in-Frequency (DIF) FFT](#decimation-in-frequency-dif-fft)
    - [2.4.1 How Much Faster Is FFT than Direct DFT on a CPU?](#241-how-much-faster-is-fft-than-direct-dft-on-a-cpu)
      - [CPU experiment: matrix DFT versus NumPy FFT](#cpu-experiment-matrix-dft-versus-numpy-fft)
    - [2.4.2 Is FFT Actually Deployed on CPUs in Real Systems?](#242-is-fft-actually-deployed-on-cpus-in-real-systems)
    - [2.4.3 When Can a GPU Greatly Accelerate FFT?](#243-when-can-a-gpu-greatly-accelerate-fft)
      - [Case 1: many independent transforms](#case-1-many-independent-transforms)
      - [Case 2: one sufficiently large transform](#case-2-one-sufficiently-large-transform)
      - [Case 3: the data already resides on the GPU](#case-3-the-data-already-resides-on-the-gpu)
      - [Why GPU FFT is not identical to neural-network acceleration](#why-gpu-fft-is-not-identical-to-neural-network-acceleration)
      - [GPU, FPGA, and DSP are all parallel](#gpu-fpga-and-dsp-are-all-parallel)
      - [Practical decision guide](#practical-decision-guide)
    - [2.4.6 Computational Complexity](#246-computational-complexity)
    - [2.4.7 Bit-Reversal Permutation](#247-bit-reversal-permutation)
- [Part III: Digital Filter Structures and Design](#part-iii-digital-filter-structures-and-design)
  - [3.0 Characterizing Discrete-Time Systems](#30-characterizing-discrete-time-systems)
    - [3.0.1 The Difference Equation — Computational Recipe for a Filter](#301-the-difference-equation--computational-recipe-for-a-filter)
    - [3.0.2 The Impulse Response — Complete Characterization of an LTI System](#302-the-impulse-response--complete-characterization-of-an-lti-system)
    - [3.0.3 The Frequency Response — What the Filter Does in the Frequency Domain](#303-the-frequency-response--what-the-filter-does-in-the-frequency-domain)
    - [3.0.4 FIR vs. IIR — The Fundamental Design Choice](#304-fir-vs-iir--the-fundamental-design-choice)
  - [3.1 FIR Filter Implementations](#31-fir-filter-implementations)
    - [3.1.1 Direct Form — Transversal Filter](#311-direct-form--transversal-filter)
    - [3.1.2 Cascade Form](#312-cascade-form)
    - [3.1.3 Recursive Realization and Comb Filter](#313-recursive-realization-and-comb-filter)
    - [3.1.4 Frequency-Sampling Form](#314-frequency-sampling-form)
  - [3.2 IIR Filter Implementations](#32-iir-filter-implementations)
    - [3.2.1 Direct Form I](#321-direct-form-i)
    - [3.2.2 Direct Form II — Canonical Form](#322-direct-form-ii--canonical-form)
    - [3.2.3 Cascade Form](#323-cascade-form)
    - [3.2.4 Parallel Form](#324-parallel-form)
  - [3.3 Digital Filter Design](#33-digital-filter-design)
    - [3.3.1 Ideal and Practical Frequency Responses](#331-ideal-and-practical-frequency-responses)
    - [3.3.2 FIR Filter Design: Window Method, Frequency-Sampling Method, Kaiser Formula](#332-fir-filter-design-window-method-frequency-sampling-method-kaiser-formula)
    - [3.3.3 IIR Filter Design: Impulse Invariance, Bilinear Transform, Frequency Transformation](#333-iir-filter-design-impulse-invariance-bilinear-transform-frequency-transformation)
- [Part IV: Special Sequences and Corresponding Filters](#part-iv-special-sequences-and-corresponding-filters)
  - [4.1 Allpass Sequences and Allpass Filters](#41-allpass-sequences-and-allpass-filters)
    - [4.1.1 Definition and Properties](#411-definition-and-properties)
    - [4.1.2 Group Delay of Allpass Filters — Proof That Group Delay is Always Positive](#412-group-delay-of-allpass-filters--proof-that-group-delay-is-always-positive)
  - [4.2 Minimum-Phase Sequences and Minimum-Phase Filters](#42-minimum-phase-sequences-and-minimum-phase-filters)
    - [4.2.1 Definition](#421-definition)
    - [4.2.2 Theorem 1.1: Minimum-Phase / Allpass Decomposition](#422-theorem-11-minimum-phase--allpass-decomposition)
  - [4.3 Linear-Phase Sequences and Linear-Phase Filters](#43-linear-phase-sequences-and-linear-phase-filters)
    - [4.3.1 Strict and Generalized Linear Phase](#431-strict-and-generalized-linear-phase)
    - [4.3.2 Four Types of Linear-Phase FIR Filters](#432-four-types-of-linear-phase-fir-filters)
    - [4.3.3 Applicable Filter Types per Class](#433-applicable-filter-types-per-class)
  - [4.4 Positive Semi-Definite Sequences](#44-positive-semi-definite-sequences)
    - [4.4.1 Autocorrelation Sequences and Power Spectral Non-Negativity](#441-autocorrelation-sequences-and-power-spectral-non-negativity)
    - [4.4.2 Theorem 1.2: Zero Pairing in Rational Positive Semi-Definite Sequences](#442-theorem-12-zero-pairing-in-rational-positive-semi-definite-sequences)
- [Chapter 1 Summary](#chapter-1-summary)
  - [Looking Ahead](#looking-ahead)

---

## Notation and Variable Definitions

All symbols used in this chapter are collected below. Where one symbol carries different meanings in different sections, the context is explicitly noted.

### Time, Frequency, and Index Variables

| Symbol | Definition | Unit |
|--------|-----------|------|
| $t$ | Continuous time | s |
| $n$ | Discrete time index ($n \in \mathbb{Z}$) | sample |
| $f$ | [Analog cyclic frequency](#sym-f) | Hz |
| $f_s = 1/T_s$ | [Sampling rate](#sym-fs) | Hz |
| $f_c$ | [Carrier frequency (§1.3.4)](#134-spectral-translation-up-conversion-and-the-apparent-doubling-of-bandwidth) | Hz |
| $f_1,\, f_2$ | [Lower/upper band edges of a bandpass signal (§1.3.3)](#133-bandpass-signals-and-the-bandpass-sampling-theorem) | Hz |
| $T_s = 1/f_s$ | [Sampling period](#sym-fs) | s/sample |
| $B$ | [Signal bandwidth (one-sided baseband)](#sym-B) | Hz |
| $\Omega = 2\pi f \in [-\pi/T_s,\,\pi/T_s]$ | [Analog angular frequency](#sym-Omega) | rad/s |
| $\omega = \Omega T_s \in [-\pi,\pi]$ | [Digital angular frequency](#how-to-interpret-radsample) | rad/sample |
| $\omega_k = 2\pi k/N$ | $k$-th [DFT frequency bin (§2.3.1)](#231-from-dtft-to-dft-uniform-frequency-sampling) | rad/sample |
| $\omega_c$ | [Digital cutoff frequency (§3.3.1)](#331-ideal-and-practical-frequency-responses) | rad/sample |
| $\omega_p,\,\omega_s$ | [Passband/stopband edge frequencies (§3.3.1)](#331-ideal-and-practical-frequency-responses) | rad/sample |
| $\omega_0$ | [Fixed oscillation frequency in exponential sequences (§1.4.4)](#144-complex-exponential-sequence-ejomega_0-n) | rad/sample |
| $\Delta\omega = \omega_s - \omega_p$ | [Filter transition bandwidth (§3.3.2)](#sym-delta-omega) | rad/sample |
| $k$ | [DFT bin index (§2.3.1)](#231-from-dtft-to-dft-uniform-frequency-sampling); summation index (context determines) | — |
| $l$ | [Multipath channel tap index (§1.4.6)](#how-to-interpret-a-multipath-channel-tap) | — |
| $m$ | [Image row index (§1.1.2)](#112-image-signals); [FIR coefficient index (§3.1.1)](#311-direct-form--transversal-filter) | — |
| $q$ | [Integer subsampling factor in bandpass sampling theorem (§1.3.3)](#133-bandpass-signals-and-the-bandpass-sampling-theorem) | — |

<a id="sym-f"></a>The analog cyclic frequency $f$ counts how many complete cycles of a sinusoid pass each second. $f$ hertz means $f$ cycles per second, so one cycle lasts $T = 1/f$ seconds. Drag $f$ and press Play: the dot traces $x_a(t)=\sin(2\pi f t)$ over 4 seconds, and the bracket under the plot marks one cycle. The circle at the left shows the same clock as a rotation: its point turns through $2\pi$ radians — one full turn — for every cycle of the wave, and its height is exactly the wave's value at that instant.

{% include figures/analog-cyclic-frequency.html %}

<a id="sym-Omega"></a>Since each cycle carries $2\pi$ radians, $f$ cycles per second is $\Omega = 2\pi f$ radians per second — the analog angular frequency in the table above.

<a id="sym-fs"></a>The sampling rate $f_s$ counts how many samples are taken of the wave each second. $f_s$ hertz means $f_s$ samples per second, so consecutive samples sit $T_s = 1/f_s$ seconds apart. Drag $f_s$ and press Play: stems appear along a fixed 1 Hz wave $x_a(t)=\sin(2\pi t)$, and the bracket marks one sample period $T_s$. The circle at the left shows the same second as a rotation: its point turns through $2\pi$ radians each second, the dots on its rim are the samples — one turn cut into $f_s$ equal parts — and its height is exactly the wave's value at that instant.

{% include figures/sampling-rate.html %}

Sampling is what turns the continuous clock $t$ into the discrete index $n$: the $n$-th sample sits at $t = nT_s$, which is why every digital frequency below is measured per sample step.

#### How to Interpret `rad/sample`?

The unit **radians per sample** means:

> Every time the discrete-time index advances by one sample, the sinusoid's phase advances by $\omega$ radians.

Start with a continuous-time sinusoid

$$x_a(t)=\cos(\Omega t+\phi),$$

where $\Omega$ has units of rad/s. Sampling at $t=nT_s$ gives

$$x[n]=x_a(nT_s)=\cos(\Omega nT_s+\phi)=\cos(\omega n+\phi),$$

so

$$\boxed{\omega=\Omega T_s}.$$

The units follow directly:

$$\frac{\text{rad}}{\text{s}}\times\frac{\text{s}}{\text{sample}}
=\frac{\text{rad}}{\text{sample}}.$$

Because $n$ is a sample index, the phase at sample $n$ is $\theta[n]=\omega n+\phi$. Moving to the next sample gives

$$\theta[n+1]-\theta[n]
=\bigl(\omega(n+1)+\phi\bigr)-\bigl(\omega n+\phi\bigr)
=\omega.$$

Thus, `per sample` does not describe what happens *inside* one sample. It describes the phase change **from one sample to the next**.

For example, if $\omega=\pi/2$ rad/sample, the phase advances by $90^\circ$ at each sample:

| Sample $n$ | Phase $\omega n$ | $\cos(\omega n)$ |
|---:|---:|---:|
| 0 | $0^\circ$ | 1 |
| 1 | $90^\circ$ | 0 |
| 2 | $180^\circ$ | -1 |
| 3 | $270^\circ$ | 0 |
| 4 | $360^\circ$ | 1 |

Therefore, the number of samples per cycle is

$$N_0=\frac{2\pi}{\omega}.$$

For $\omega=\pi/2$, this gives $N_0=4$ samples per cycle. More generally,

$$\boxed{\omega=\frac{2\pi f}{f_s}}, \qquad
\boxed{\frac{\omega}{2\pi}=\frac{f}{f_s}},$$

so $\omega/(2\pi)$ is the fraction of a full cycle completed per sample.

Move the $\omega$ slider, then use Play, Step, or Reset: the rotating phasor on the left and the samples $x[n]=\cos(\omega n)$ on the right change together.

{% include figures/digital-frequency.html %}

> **Dimensional note.** Formally, radians are dimensionless in SI. Writing rad/sample is nevertheless useful because it distinguishes digital angular frequency from analog angular frequency in rad/s and emphasizes that the phase increment is measured per discrete index step.

### Signals and Sequences

| Symbol | Definition |
|--------|-----------|
| $x_a(t)$ | Continuous-time (analog) input signal |
| $y_a(t)$ | Continuous-time (analog) output signal, after digital-to-analog conversion ([§1.3.1](#131-system-pipeline)) |
| $p(t) = \sum_{n}\delta(t-nT_s)$ | Ideal Dirac comb (impulse train) used in sampling model |
| $x_s(t) = x_a(t)\cdot p(t)$ | Ideally sampled signal |
| $x(n) = x_a(nT_s)$ | Discrete-time sequence (uniform samples of $x_a$) |
| $y(n)$ | Discrete-time output sequence |
| $h(n)$ | Impulse response of a discrete-time LTI system |
| $h_d(n)$ | Ideal (desired) impulse response in FIR window design |
| $h_{ap}(n)$ | Impulse response of an allpass filter |
| $h_m(n)$ | Impulse response of a minimum-phase filter |
| $r_x(n) = x(n)\ast x^{\ast}(-n)$ | Autocorrelation sequence of $x(n)$ |
| $\tilde{x}(n) = x(\langle n\rangle_N)$ | Periodic extension of finite-length $x(n)$, period $N$ |
| $\delta(n)$ | Unit impulse: $1$ at $n=0$, $0$ elsewhere |
| $u(n)$ | Unit step: $1$ for $n\ge 0$, $0$ for $n<0$ |
| $\alpha^n u(n)$ | Causal exponential sequence with scalar base $\alpha$ |
| $x(m,n)$ | 2D image signal (intensity at pixel row $m$, column $n$) |
| $x_k(m,n)$ | $k$-th video frame |
| $w(n)$ | **(a)** Window function in FIR design (§3.3.2); **(b)** [Additive ambient noise in the multipath model (§1.4.6)](#sym-multipath) — context determines |

### Transforms and Spectral Functions

| Symbol | Definition |
|--------|-----------|
| $X_a(f)$ | Continuous Fourier transform of $x_a(t)$ |
| $X_s(f)$ | Fourier transform of sampled signal $x_s(t)$; periodic copies of $X_a(f)$ at spacing $f_s$ |
| $X(e^{j\omega}) = \sum_n x(n)e^{-j\omega n}$ | DTFT of $x(n)$ |
| $X(z) = \sum_n x(n)z^{-n}$ | z-Transform of $x(n)$, $z\in\mathbb{C}$ |
| $X(k) = \sum_{n=0}^{N-1}x(n)W_N^{nk}$ | $k$-th DFT coefficient (§2.3) |
| $\tilde{X}(k)$ | DFS coefficient of periodic sequence $\tilde{x}(n)$ |
| $H(e^{j\omega})$ | System frequency response (DTFT of $h(n)$) |
| $H(z)$ | System transfer function (z-transform of $h(n)$) |
| $W_N = e^{-j2\pi/N}$ | DFT twiddle factor |
| $\mathbf{W}_N = [W_N^{kn}]$ | $N\times N$ DFT matrix with row/column indices $k,n=0,\ldots,N-1$ |
| $R(e^{j\omega})$ | DTFT of autocorrelation $r_x(n)$ |
| $R(z)$ | z-Transform of autocorrelation $r_x(n)$ |
| $P_x(e^{j\omega}) = \lvert X(e^{j\omega})\rvert^2$ | Power spectral density (PSD) of $x(n)$ |
| $\mathbf{R} = [r_x(i-j)]_{i,j}$ | Autocorrelation matrix (Hermitian Toeplitz) |

### Laplace and z-Domain Variables

| Symbol | Definition |
|--------|-----------|
| $s = \sigma + j\Omega$ | Complex Laplace frequency variable |
| $\sigma = \mathrm{Re}(s)$ | Damping factor (unit: Np/s, Neper per second$^{\dagger}$); $\sigma<0$: exponential decay, $\sigma>0$: exponential growth, $\sigma=0$: pure sinusoid (imaginary axis) |
| $z = re^{j\omega}$ | Complex z-domain variable (polar form) |
| $r = \lvert z\rvert = e^{\sigma T_s}$ | Magnitude of $z$ |
| $z = e^{sT_s}$ | s-plane to z-plane mapping |
| $\mathrm{ROC}$ | Region of Convergence: $\lbrace z\in\mathbb{C}:\sum_n\lvert x(n)\rvert\lvert z\rvert^{-n}<\infty\rbrace $ |
| $\langle n\rangle_N = n\bmod N$ | Modulo-$N$ reduction of integer $n$ |

> $^{\dagger}$**Neper (Np)** is a logarithmic unit for amplitude ratios based on the natural logarithm: $1\,\text{Np} = \ln(A_1/A_2)$, corresponding to an amplitude ratio of $e \approx 2.718$. Conversion: $1\,\text{Np} = 20/\ln(10)\,\text{dB} \approx 8.686\,\text{dB}$. In the Laplace domain, $s = \sigma + j\Omega$ corresponds to the time-domain signal $e^{st} = e^{\sigma t}e^{j\Omega t}$: the real part $\sigma$ (Np/s) sets the exponential growth/decay rate of the amplitude, while the imaginary part $\Omega$ (rad/s) sets the oscillation frequency. For example, $\sigma = -2\,\text{Np/s}$ means the amplitude decays to $e^{-2} \approx 13.5\%$ of its initial value per second.

### LTI System and Filter Parameters

| Symbol | Definition |
|--------|-----------|
| $N$ | **(a)** DFT/FFT length (§2.3); **(b)** IIR filter order (§3.0, §3.2); **(c)** Length of FIR filter (§3.1.3); always stated in context |
| $M$ | **(a)** FIR filter order (taps $= M+1$, §3.1); **(b)** Image height in pixels (§1.1.2) |
| $a_k$ | Feedforward (numerator) coefficients of LCCDE |
| $b_k$ | Feedback (denominator) coefficients of LCCDE ($b_0=1$ by convention) |
| $A(z) = \sum_{k=0}^{M}a_k z^{-k}$ | Numerator polynomial of $H(z)$ |
| $B(z) = \sum_{k=0}^{N}b_k z^{-k}$ | Denominator polynomial of $H(z)$ |
| $v(n)$ | Internal state variable in IIR Direct Form II (§3.2.2); distinct from unit step $u(n)$ |
| $\delta_1,\,\delta_2$ | Passband ripple / stopband attenuation (linear scale) |
| $R_p,\,A_s$ | Passband ripple / stopband attenuation (dB) |
| $\alpha$ | **(a)** Base of exponential sequence $\alpha^n u(n)$ and pole of first-order IIR/allpass, $\lvert\alpha\rvert<1$ (§1.4.3, §3.2, §4.1); **(b)** Constant group delay in samples (§4.3.1 only — local meaning, distinct from (a)) |
| $\beta$ | **(a)** Kaiser window shape parameter (§3.3.2); **(b)** Linear-phase FIR phase offset $\beta\in\lbrace 0,\pm\pi/2\rbrace $ (§4.3.1 only) |
| $r$ | **(a)** Magnitude $\lvert z\rvert$ of the z-domain variable; **(b)** Decay parameter in sequences $r^n\cos(\omega_0 n)u(n)$ (§2.2.3) |

### Allpass, Minimum-Phase, and Spectral Factorization

| Symbol | Definition |
|--------|-----------|
| $H_{ap}(z)$ | Allpass filter transfer function: $\lvert H_{ap}(e^{j\omega})\rvert=1\ \forall\omega$ |
| $H_m(z)$ | Minimum-phase filter / minimum-phase factor in decomposition |
| $\alpha_k$ | $k$-th pole of allpass filter, $\lvert\alpha_k\rvert<1$ |
| $\tau(\omega) = -d(\angle H)/d\omega$ | Group delay |
| $\sigma^2$ | Scalar gain in spectral factorization $R(z)=\sigma^2 H_m(z)H_m^{\ast}(1/z^{\ast})$ |

### Multipath Propagation Model

| Symbol | Definition |
|--------|-----------|
| $h(l)$ | [Discrete channel impulse response tap at delay $lT_s$](#how-to-interpret-a-multipath-channel-tap) |
| $L$ | [Number of significant channel taps](#sym-multipath) |
| $\tau_p$ | [Continuous delay of physical propagation path $p$](#147-extension-from-physical-paths-to-taps) |
| $c_p$ | [Gain of path $p$: real, signed; negative after an odd number of surface reflections](#147-extension-from-physical-paths-to-taps) |
| $l_p$ | [Tap that path $p$ is rounded into, $\operatorname{round}(\tau_p/T_s)$](#147-extension-from-physical-paths-to-taps) |
| $g(\tau)$ | [End-to-end pulse of source and receive filter, observed for a single perfect path](#147-extension-from-physical-paths-to-taps) |
| $h_g(\tau)$ | [Band-limited continuous-time channel response, sampled to give $h(l)$](#147-extension-from-physical-paths-to-taps) |

---

# Part I: Digital Signals and DSP Overview

---

### Guiding Question

An underwater vehicle samples a sonar echo at $f_s=8\,\text{kHz}$. The useful echo lasts $3.25\,\text{ms}$. One range cell holds $x(n)=[2,1,-1]$. The propagation path has two components, the direct path and a seabed reflection one sample later, so $h(n)=[1,0.5]$.

1. How many samples cover the echo?
2. What output $y(n)$ is recorded, and where is its peak?
3. Is the path causal and BIBO stable?

Part I builds the tools needed to answer these questions. Question 1 needs the relation between the [sampling rate and the sampling period](#sym-fs), $T_s=1/f_s$. Questions 2 and 3 need the convolution sum and the tests for causality and BIBO stability, given in [§1.4.5](#145-from-impulses-to-convolution-lti-systems-causality-and-stability); [§1.4.6](#146-multipath-propagation-as-a-convolution) shows why a propagation path is such a system. The worked answer is at the [end of §1.4](#answer-to-the-guiding-question).

---

> 📖 Textbook §1.1 (Random Signals overview); §2.1 (Discrete-Time Signals)

---

**Part I: Digital Signals and DSP Overview**

- [1.1 Basic Types and Examples of Digital Signals](#11-basic-types-and-examples-of-digital-signals)
- <a href="#12-applications-of-digital-signal-processing" style="color: #a0a0a0;">1.2 Applications of Digital Signal Processing</a>
- <a href="#13-general-digital-signal-processing-system" style="color: #a0a0a0;">1.3 General Digital Signal Processing System</a>
- <a href="#14-elementary-sequences-fundamental-building-blocks" style="color: #a0a0a0;">1.4 Elementary Sequences (Fundamental Building Blocks)</a>
- <a href="#15-the-two-fundamental-problems-of-dsp" style="color: #a0a0a0;">1.5 The Two Fundamental Problems of DSP</a>

---

## 1.1 Basic Types and Examples of Digital Signals

A **digital signal** is a discrete-time, discrete-amplitude representation of a physical quantity. It arises from sampling and quantizing a continuous-time analog signal.

### 1.1.1 Speech Signals

A speech signal is a **one-dimensional time-domain discrete sequence**. A continuous pressure wave $x_a(t)$ is sampled at rate $f_s$ (typically 8–16 kHz for speech, 44.1 kHz for music) to produce $x(n) = x_a(nT_s)$ where $T_s = 1/f_s$.

> ![Figure 1.1 speech waveform](<./CourseADSP2026/Fig/Chapter_1/fig_1_1.png>)
>
> *Figure 1.1: A speech signal sampled at a fixed rate, shown as a discrete sequence in the time domain. Voiced segments (vowels) exhibit quasi-periodic structure; unvoiced segments (fricatives) appear noise-like.*

### 1.1.2 Image Signals

An image signal is a **two-dimensional discrete sequence** $x(m, n)$, where $(m, n)$ indexes the row and column of a pixel. Grayscale images have scalar values; color images have vector values (e.g., RGB). Standard digital image resolutions range from $320 \times 240$ (VGA) to $3840 \times 2160$ (4K).

$$x(m, n), \quad m = 0, 1, \ldots, M-1;\; n = 0, 1, \ldots, N-1$$

> ![Figure 1.2 image pixel](<./CourseADSP2026/Fig/Chapter_1/fig_1_2.jpg>)
>
> *Figure 1.2: An image signal — 2D pixel array. Each element $x(m,n)$ stores intensity (grayscale) or a color vector.*

### 1.1.3 Video Signals

A video signal is a **dynamic image sequence**: a series of image frames $x_k(m,n)$ indexed by frame number $k$, captured at a frame rate (typically 25, 30, or 60 fps). Video introduces temporal correlation in addition to spatial correlation, requiring 3D signal processing.

$$\text{Video:} \quad \lbrace x_k(m,n)\rbrace_{k=0}^{K-1}, \quad k = \text{frame index}$$

The large data volume of uncompressed video (e.g., 1080p at 30 fps $\approx$ 1.5 Gbps) motivates video compression standards such as H.264, H.265/HEVC, and AV1.

### 1.1.4 Underwater Acoustic Signals

Underwater acoustic reconnaissance listens to the sea and asks what is out there. A hydrophone converts sound pressure into a voltage $x_a(t)$, and the receiver samples it at $f_s$ to obtain $x(n)=x_a(nT_s)$. A reconnaissance receiver records two main kinds of signal:

- **Ship-radiated noise.** A ship or submarine radiates noise from its propeller and machinery. Its spectrum has a broadband part, from flow noise and propeller cavitation, and narrowband **line components**. Propeller lines sit at the blade rate (shaft rotation rate times the number of blades) and its harmonics. Line frequencies help identify a target, so passive sonar searches the spectrum for them, using the DFT and FFT of Part II.
- **Intercepted active sonar pulses.** When another platform transmits a sonar ping, the reconnaissance receiver hears it on a one-way path, before the transmitter hears its own two-way echo. Common pulse types are CW tone bursts and LFM chirps (§1.1.5). Measuring a pulse's frequency, duration and repetition interval helps identify the emitter.

Both reach the hydrophone through the same water, and neither arrives only once. Besides the direct path, each signal reaches the hydrophone after reflections from the sea surface and the seabed, and in deep water also along refracted paths. Each of these paths is longer than the direct one, so its copy arrives later and weaker, and a reflection from the sea surface also inverts the sign of the pressure. The hydrophone records the sum of all these copies, together with the ambient noise of the sea. This **multipath propagation** reshapes every signal the receiver records. §1.4.6 turns it into a model, once the convolution sum is available.

### 1.1.5 Active Sonar Pulses

§1.1.4 listed intercepted sonar pings among the signals a reconnaissance receiver records. Their shapes are not arbitrary. Each shape solves a problem of the transmitting sonar, so we first look at the pulse from the transmitter's side.

An active sonar sends a pulse and listens for its echo. The echo delay $\tau$ gives the target range $R=c\tau/2$; the factor 2 is there because the sound travels out and back. With $c\approx 1500$ m/s, an echo that returns 10 s after the ping places the target at 7.5 km.

The sonar asks two things of its pulse, and they conflict. First, the echo must stand above the ambient noise of the sea. The transducer limits the peak power, so the only way to put more energy into the echo is a longer pulse. Second, two targets close in range must give separate echoes. Echoes whose delays differ by less than the pulse duration $T$ overlap and merge into one. The **range resolution** is therefore $\Delta R = cT/2$, and fine resolution needs a short pulse.

**CW tone burst.** The simplest pulse is a sinusoid of one frequency $f_0$, switched on for $T$ seconds (CW, continuous wave). It meets the conflict head-on. A 1 s burst carries much energy but resolves only $\Delta R = 1500\times 1/2 = 750$ m. A 1 ms burst resolves 0.75 m but carries one thousandth of the energy. The CW pulse is still used, for another purpose. A moving target shifts the echo frequency (the Doppler shift), and on a single-frequency pulse this shift is easy to measure, so the sonar learns the target's radial speed.

**Linear frequency modulation (LFM, or chirp).** The chirp escapes the conflict. Its frequency rises linearly across the pulse. A chirp of duration $T$ that sweeps a bandwidth $B$ is

$$x(t) = \text{rect}\!\left(\frac{t-T/2}{T}\right)\sin\!\big(2\pi f_0t+\pi\mu t^2\big), \quad \mu = B/T \text{ (chirp rate)}.$$

The phase turns at the rate $f_0+\mu t$ cycles per second, so the instantaneous frequency rises linearly from $f_0$ to $f_0+B$ during the pulse. Figure 1.4 draws the case $f_0=0$.

> **Notation — rect.** The rectangular window is
> $$\text{rect}(u) = \begin{cases} 1, & \lvert u\rvert \le \tfrac{1}{2} \\ 0, & \lvert u\rvert \gt \tfrac{1}{2} \end{cases}$$
> (the value at the edges is a convention and does not matter). So $\text{rect}(t/T)$ is a gate of width $T$ centred on $t=0$, and $\text{rect}\big((t-T/2)/T\big)$ is open for $0\le t\le T$. It cuts the otherwise endless chirp down to one pulse of duration $T$: the sonar transmits for $T$ seconds, then stops.

Because each part of the chirp has its own frequency, the receiver can tell the start of an echo from its end. It delays the early, low-frequency part more than the late, high-frequency part, so that all parts of the echo line up in time and add into one short peak. This is **pulse compression**. The peak is about $1/B$ wide instead of $T$, so the range resolution becomes $\Delta R\approx c/(2B)$. The energy is still that of the whole long pulse.

With $T=1$ s and $B=1$ kHz, the chirp carries the energy of the 1 s CW burst and resolves $1500/(2\times 1000)=0.75$ m, like the 1 ms burst. The product $BT=1000$ is the compression ratio. The receiver that performs the compression is the matched filter of Chapter 6, §5.

**Stepped-frequency pulse trains.** A sonar must also decide how often to ping. An echo from range $R$ returns $2R/c$ after its ping. If the next ping on the same frequency goes out earlier, the late echo of the old ping lands in the listening window of the new one, and the sonar assigns it a wrong, too short range. To search out to 15 km, a single-frequency sonar must therefore wait $2\times 15000/1500 = 20$ s between pings, which gives a slow update on a moving target. A stepped-frequency train solves this. Successive pings use different centre frequencies $f_1, f_2, \ldots$. Each echo returns on its own frequency, so the receiver separates the echoes with filters and knows which ping each belongs to. With four frequencies, the sonar can ping every 5 s and still cover 15 km.

For the reconnaissance receiver, these design choices work in reverse. The transmitter chose its parameters for its own task, so measuring them from the samples $x(nT_s)$ reveals that task. The swept bandwidth $B$ gives the emitter's range resolution $c/(2B)$. The interval between pings on the same frequency gives the farthest range it is searching. When the sonar shortens this interval, or switches from long LFM pulses to short ones or to CW, it has often found a target and is tracking it. Together with the frequency pattern across pulses, these features also help identify the emitter type.

> ![Figure 1.4](<./CourseADSP2026/Fig/Chapter_1/fig_1_4.png>)
>
> *Figure 1.4: Active sonar pulses — (left) LFM chirp with linearly increasing instantaneous frequency; (right) stepped-frequency pulse train, with a different centre frequency for each ping.*

---

**Part I: Digital Signals and DSP Overview**

- <a href="#11-basic-types-and-examples-of-digital-signals" style="color: #a0a0a0;">1.1 Basic Types and Examples of Digital Signals</a>
- [1.2 Applications of Digital Signal Processing](#12-applications-of-digital-signal-processing)
- <a href="#13-general-digital-signal-processing-system" style="color: #a0a0a0;">1.3 General Digital Signal Processing System</a>
- <a href="#14-elementary-sequences-fundamental-building-blocks" style="color: #a0a0a0;">1.4 Elementary Sequences (Fundamental Building Blocks)</a>
- <a href="#15-the-two-fundamental-problems-of-dsp" style="color: #a0a0a0;">1.5 The Two Fundamental Problems of DSP</a>

---

## 1.2 Applications of Digital Signal Processing

DSP methods underpin virtually every modern technology domain:

| Domain | Key DSP Tasks |
|--------|--------------|
| **Multimedia processing** | Filtering, enhancement, compression (MP3, JPEG, H.265), speech/face recognition |
| **Underwater acoustic reconnaissance** | Passive detection of ship-radiated noise, line-spectrum analysis, interception and parameter estimation of sonar pulses, DOA estimation with hydrophone arrays, target classification |
| **Active sonar** | Waveform design, pulse compression, echo detection, localization |
| **Biomedical engineering** | ECG/EEG monitoring, ultrasound imaging, diagnostic signal processing |
| **Geophysics and meteorology** | Seismic data processing, weather signal analysis, oil exploration |
| **Automatic control** | Digital PID controllers, state estimation (Kalman filter), adaptive systems |

---

**Part I: Digital Signals and DSP Overview**

- <a href="#11-basic-types-and-examples-of-digital-signals" style="color: #a0a0a0;">1.1 Basic Types and Examples of Digital Signals</a>
- <a href="#12-applications-of-digital-signal-processing" style="color: #a0a0a0;">1.2 Applications of Digital Signal Processing</a>
- [1.3 General Digital Signal Processing System](#13-general-digital-signal-processing-system)
- <a href="#14-elementary-sequences-fundamental-building-blocks" style="color: #a0a0a0;">1.4 Elementary Sequences (Fundamental Building Blocks)</a>
- <a href="#15-the-two-fundamental-problems-of-dsp" style="color: #a0a0a0;">1.5 The Two Fundamental Problems of DSP</a>

---

## 1.3 General Digital Signal Processing System

### 1.3.1 System Pipeline

In a reconnaissance receiver, the hydrophone delivers a continuous-time signal $x_a(t)$ of bandwidth $B$ Hz. The receiver processes it as follows:

$$x_a(t) \xrightarrow{\text{anti-aliasing filter}} \xrightarrow{\text{sampling at } f_s} x(n) \xrightarrow{\text{digital processing}} y(n) \longrightarrow \text{detections and parameter estimates}$$

1. **Anti-aliasing filter**: Lowpass filter with cutoff $f_s/2$ — removes frequency components above $f_s/2$ to prevent aliasing.

   > **Where do the periodic spectral copies come from?** Model ideal sampling as multiplication by an impulse train (a Dirac comb):
   >
   > $$x_s(t)=x_a(t)\,p(t),\qquad p(t)=\sum_n\delta(t-nT_s).$$
   >
   > Multiplication in time is convolution in frequency. The Fourier transform of an impulse train with spacing $T_s$ is another impulse train, with spacing $f_s=1/T_s$:
   >
   > $$P(f)=f_s\sum_k\delta(f-kf_s).$$
   >
   > Convolving $X_a(f)$ with one impulse $\delta(f-kf_s)$ places a copy of $X_a(f)$ at $kf_s$. Summing over all $k$ gives the periodic spectrum
   >
   > $$X_s(f)=f_s\sum_k X_a(f-kf_s).$$
   >
   > *The same result without impulse trains.* At the sampling instants, frequencies $f$ and $f+kf_s$ produce identical samples, because $f_sT_s=1$:
   >
   > $$e^{j2\pi(f+kf_s)nT_s}=e^{j2\pi fnT_s}\,e^{j2\pi kn}=e^{j2\pi fnT_s}.$$
   >
   > The samples cannot tell these frequencies apart, so the sampled spectrum must repeat every $f_s$.
   >
   > **Why is the cutoff exactly $f_s/2$?** The baseband copy occupies $[-f_s/2,\,f_s/2]$ and the next copy occupies $[f_s/2,\,3f_s/2]$, so they meet at $f_s/2$. Any energy above $f_s/2$ that reaches the sampler falls into the neighbouring copy. After that, no digital filter can separate the two contributions: aliasing is irreversible. The frequency $f_s/2$ is called the **Nyquist frequency** (or folding frequency). The anti-aliasing filter enforces $B\le f_s/2$ *before* sampling, whether or not the input already satisfies it.

2. **Analog-to-digital conversion**: Samples $x_a(t)$ at rate $f_s \geq 2B$ and quantizes to $b$ bits.

   > **Why $f_s \geq 2B$, and not $f_s \geq B$?** A real signal's spectrum is two-sided: it occupies $[-B,B]$, a total width of $2B$ (see *Why can frequency be negative?* in §1.3.2). All of that width must fit inside one spectral period $f_s$.
   >
   > A concrete failure at $f_s=B$: sample $x_a(t)=\cos(2\pi Bt)$ at $t=n/B$. Then
   >
   > $$x(n)=\cos(2\pi n)=1\quad\text{for every } n.$$
   >
   > The samples are constant. One sample per cycle cannot tell an oscillation from a constant; at least two samples per cycle are needed.
   >
   > **Why "$b$" bits?** Unlike $f_s\ge 2B$, the bit depth $b$ is an engineering choice, not a mathematical requirement. It sets $2^b$ amplitude levels and trades quantization noise against bit rate. Each extra bit adds about 6 dB of signal-to-quantization-noise ratio:
   >
   > $$\text{SQNR}\approx 6.02\,b+1.76\ \text{dB}.$$
   >
   > Typical values: $b=16$ (CD audio) and $b=24$ (studio and scientific acoustic recording).

3. **Digital processing**: Filtering the samples with an impulse response $h(n)$ (§1.4.5), or more generally any digital signal processing algorithm.
4. **Output**: The output of a reconnaissance receiver is information, not a waveform. It decides whether a signal is present and estimates its parameters: line frequencies, pulse duration, bandwidth, repetition interval and bearing. These results are displayed and recorded as numbers.

Many textbooks end the chain differently. A digital-to-analog converter and a reconstruction filter turn $y(n)$ back into a continuous signal $y_a(t)$, as in audio playback. A reconnaissance receiver uses this step only on a side branch. The operator listens to the filtered hydrophone signal through headphones, because the ear is good at classifying ship noise.

### 1.3.2 Sampling Theorem and Bandlimited Condition

<a id="sym-B"></a>**Nyquist–Shannon Sampling Theorem**: A continuous-time signal $x_a(t)$ with bandwidth $B$ Hz (i.e., $X_a(f) = 0$ for $\lvert f\rvert \gt B$) can be perfectly reconstructed from its samples $x(n) = x_a(nT_s)$ if and only if:

$$f_s = \frac{1}{T_s} \geq 2B$$

The minimum sampling rate $f_s = 2B$ is the **Nyquist rate**.

> **Why can frequency be negative?** Negative frequency comes from writing real signals with complex exponentials. By Euler's formula,
>
> $$\cos(2\pi ft) = \tfrac12 e^{j2\pi ft} + \tfrac12 e^{-j2\pi ft}.$$
>
> A real sinusoid needs both $+f$ and $-f$ so that the imaginary parts cancel. For any real signal this gives conjugate symmetry:
>
> $$X_a(-f) = X_a^{\ast}(f).$$
>
> The negative half carries no new information, but it still occupies the frequency axis. So "bandwidth $B$" means the spectrum occupies $[-B,B]$, a total width of $2B$. This one fact explains every factor of 2 in §1.3.
>
> Geometrically, $e^{j2\pi ft}$ is a phasor that rotates counter-clockwise for $f>0$ and clockwise for $f<0$. A real signal is its projection onto the real axis, and the projection cannot tell the two directions apart. For a complex signal, such as I/Q baseband, $+f$ and $-f$ are independent. For example, the sign of a Doppler shift tells approach from recession.

The relationship between analog frequency $f$ and digital frequency $\omega$ is:

$$\omega = 2\pi f T_s = \frac{2\pi f}{f_s}$$

Digital frequency $\omega \in [-\pi, \pi]$ corresponds to analog frequency $f \in [-f_s/2,\; f_s/2]$.

**If $f_s \lt 2B$ (undersampling)**: Spectral replicas overlap → **aliasing** — high-frequency components masquerade as low-frequency ones, irreversibly corrupting the signal.

> ![Figure 1.7](<./CourseADSP2026/Fig/Chapter_1/fig_1_7.png>)
>
> *Figure 1.7: Sampling operation — (a) continuous-time spectrum $X_a(f)$ bandlimited to $B$; (b) discrete-time spectrum when $f_s \gt 2B$ (no aliasing); (c) discrete-time spectrum when $f_s \lt 2B$ (aliasing).*

### 1.3.3 Bandpass Signals and the Bandpass Sampling Theorem

§1.3.2 implicitly assumed a **baseband (lowpass) signal**: $X_a(f) = 0$ for $\lvert f\rvert \gt B$, spectrum centered at $f = 0$. Many real signals instead are **bandpass**: their energy sits in a band $[f_1, f_2]$ away from $f = 0$ (plus its conjugate mirror $[-f_2, -f_1]$) — narrowband sonar echoes, intercepted sonar pulses, and a hydrophone channel band-pass filtered around a target's spectral lines are typical examples. The conventional bandwidth is the width of the *positive-frequency* interval, $B = f_2 - f_1$, *not* $f_2$ itself.

**Naively applying §1.3.2** would suggest $f_s \geq 2f_2$ — sampling at twice the highest frequency present — which is wasteful when $f_2 \gg B$. The **bandpass sampling theorem** (also called deliberate undersampling) shows that the true minimum sampling rate depends only on the bandwidth $B$, not on how far the band sits from $f = 0$: there exists an integer $q$, $1 \leq q \leq \lfloor f_2/B \rfloor$, such that

$$\frac{2f_2}{q} \;\leq\; f_s \;\leq\; \frac{2f_1}{q-1}$$

(for $q=1$ this reduces to the baseband condition $f_s \geq 2f_2$). When $f_2$ is an integer multiple of $B$ (the band is "harmonically aligned"), the theoretical minimum $f_s = 2B$ is achievable exactly — the *same* floor as for a baseband signal of bandwidth $B$.

The integer $q$ has a direct meaning. Sampling at $f_s$ cuts the positive frequency axis into **Nyquist zones** of width $f_s/2$. Zone $q$ spans $\big[(q-1)f_s/2,\ qf_s/2\big]$, so zone 1 is $[0, f_s/2]$, the band the samples can represent. The two inequalities say exactly that the band fits inside zone $q$: $f_2\le qf_s/2$ and $f_1\ge (q-1)f_s/2$.

A band inside one zone folds into zone 1 without landing on its own mirror, so the samples hold it undistorted. When $q$ is even, it arrives reversed in frequency. A band that crosses a zone edge folds onto its own mirror, and that is aliasing.

The figure below follows a receiver that has band-pass filtered the hydrophone signal around an intercepted sonar band of width $B=4$ kHz, by default $20$–$24$ kHz. The top panel shows the band, its mirror at negative frequency and the copies that sampling makes, with the zone edges as hairlines and any overlap in red. The shaded period from $-f_s/2$ to $f_s/2$ is what the samples hold; when there is no aliasing it contains one copy of the band and one of its mirror, $2B$ in all. The middle panel shows every $f_s$ that keeps the band inside one zone. The bottom panel shows a $21$ kHz tone from the band sampled at $12.5$ kHz: its samples trace a $4$ kHz wave, which is where the tone lands in zone 1.

Move $f_s$, drag on the middle panel, or press *Lowest rate*. Then move $f_1$: the lowest rate reaches $2B=8$ kHz only when $f_2$ is a multiple of $B$. *Play* sweeps $f_s$ upwards, so you can watch the allowed windows open and close.

{% include figures/bandpass-sampling.html %}

> **Why is the floor still $2B$, not $B$?** A real bandpass signal occupies two bands: $[f_1,f_2]$ and its mirror $[-f_2,-f_1]$, total width $2B$ (the two-sided argument of §1.3.2). Sampling wraps the frequency axis onto a circle of circumference $f_s$. If $f_s<2B$, the $2B$ of occupied spectrum cannot fit on the circle without overlap, wherever the band sits.
>
> At $f_s=B$, the copies of the positive band alone already tile the whole axis, so the copies of the mirror band land directly on top of them. At $f_s=2B$ (possible when $f_2$ is an integer multiple of $B$), positive and mirror copies alternate edge to edge with no overlap.

**General rule.** The minimum sampling rate equals the total width of the two-sided spectrum, wherever that spectrum sits: $2B$ for both baseband and bandpass signals. If the signal is first down-converted to complex I/Q baseband, $B$ complex samples per second suffice. That is still $2B$ real numbers per second.

### 1.3.4 Spectral Translation: Up-Conversion and the Apparent Doubling of Bandwidth

*Extension — optional reading.*

A natural follow-up question: if a baseband signal $x(t)$ of bandwidth $B$ is **up-converted** to a carrier frequency $f_c$ — e.g. by mixing with a real carrier, $s(t) = x(t)\cos(2\pi f_ct)$ — does the resulting bandpass signal's bandwidth grow?

By the modulation (frequency-shift) theorem,

$$S(f) = \frac{1}{2}\big[X(f-f_c) + X(f+f_c)\big]$$

Multiplying by $\cos(2\pi f_ct)$ creates two shifted copies of the whole two-sided spectrum $X(f)$, one at $+f_c$ and one at $-f_c$. Each copy keeps the full width $2B$:

- Positive lobe: $[f_c - B,\, f_c + B]$
- Mirror lobe: $[-f_c - B,\, -f_c + B]$

Nothing has grown; the same shape has only moved. What changes is the label. A baseband signal's bandwidth is quoted as $B$, its highest frequency, because the negative half $[-B,0]$ is implied. A bandpass signal's bandwidth is quoted as its full one-sided width $f_2-f_1$ (§1.3.3), which here is $2B$. The physical spectrum is the same; only the convention differs.

This is why **double-sideband (DSB)** modulation needs bandwidth $2B$: both sidebands are transmitted, and they are mirror images of each other. **Single-sideband (SSB)** modulation removes one of them, either by filtering or by mixing with a complex carrier $e^{j2\pi f_ct}$. It needs only $B$, at the cost of more complex hardware.

For sampling, bandpass-sampling the DSB signal directly (§1.3.3) requires $f_s\ge 2(2B)=4B$. That is twice the rate needed for the baseband or SSB version.

---

**Part I: Digital Signals and DSP Overview**

- <a href="#11-basic-types-and-examples-of-digital-signals" style="color: #a0a0a0;">1.1 Basic Types and Examples of Digital Signals</a>
- <a href="#12-applications-of-digital-signal-processing" style="color: #a0a0a0;">1.2 Applications of Digital Signal Processing</a>
- <a href="#13-general-digital-signal-processing-system" style="color: #a0a0a0;">1.3 General Digital Signal Processing System</a>
- [1.4 Elementary Sequences (Fundamental Building Blocks)](#14-elementary-sequences-fundamental-building-blocks)
- <a href="#15-the-two-fundamental-problems-of-dsp" style="color: #a0a0a0;">1.5 The Two Fundamental Problems of DSP</a>

---

## 1.4 Elementary Sequences (Fundamental Building Blocks)

§1.3 turned the hydrophone voltage into a sequence $x(n)$. Processing such sequences starts from a few standard ones. Four elementary sequences are the building blocks of discrete-time signal processing (§1.4.1–§1.4.4). §1.4.5 then uses the impulse to describe any LTI system, and §1.4.6 applies this description to sound travelling through the sea. §1.4.7 is optional reading.

### 1.4.1 Unit Impulse $\delta(n)$

$$\delta(n) = \begin{cases} 1, & n = 0 \\ 0, & n \neq 0 \end{cases}$$

**Sifting property** — the reason $\delta(n)$ is fundamental:

$$\sum_{n=-\infty}^{\infty} x(n)\,\delta(n-k) = x(k)$$

A shifted impulse $\delta(n-k)$ "picks out" the single value $x(k)$. Equivalently, *any* sequence decomposes into a superposition of weighted, shifted impulses:

$$\boxed{x(n) = \sum_{k=-\infty}^{\infty} x(k)\,\delta(n-k)}$$

This decomposition is the starting point for deriving the convolution sum: if a system is LTI, its response to $x(n)$ is fully determined by its response to a single $\delta(n)$ (the impulse response $h(n)$).

### 1.4.2 Unit Step $u(n)$

$$\boxed{u(n) = \begin{cases} 1, & n \geq 0 \\ 0, & n < 0 \end{cases}}$$

> **Convention**: $u(0) = 1$ (the step "turns on" at $n = 0$). This differs from the continuous-time Heaviside function, where $u(0)$ is sometimes left ambiguous or set to $\tfrac{1}{2}$; in discrete time there is no such ambiguity.

**Relationship between $u(n)$ and $\delta(n)$**:

$$u(n) = \sum_{k=0}^{\infty} \delta(n-k), \qquad \delta(n) = u(n) - u(n-1)$$

The step is the running sum of the impulse; the impulse is the first difference of the step — a discrete-time analogy of integration and differentiation.

> **Why $u(n)$ has no DTFT in the ordinary sense**: The absolute sum $\sum_{n=0}^{\infty}\lvert u(n)\rvert = \infty$ diverges, so the DTFT does not exist as a conventional integral. $u(n)$ is instead handled via the z-transform (ROC: $\lvert z\rvert>1$, §2.2.3) or via distribution theory (adding a Dirac delta at $\omega=0$ to the formal DTFT).

### 1.4.3 Real Exponential Sequence $\alpha^n u(n)$

$$\alpha^n u(n) = \begin{cases} \alpha^n, & n \geq 0 \\ 0, & n < 0 \end{cases}$$

| $\lvert\alpha\rvert$ | Behavior |
|------------|----------|
| $\lvert\alpha\rvert < 1$ | Decays to zero — stable causal system |
| $\lvert\alpha\rvert = 1$ | Sustained oscillation (or DC for $\alpha=1$) |
| $\lvert\alpha\rvert > 1$ | Grows without bound — unstable |

This is the prototype impulse response of a first-order causal IIR filter. Its z-transform $\dfrac{1}{1-\alpha z^{-1}}$ (ROC: $\lvert z\rvert>\lvert\alpha\rvert$) is the single most-used entry in the z-transform table (§2.2.3).

### 1.4.4 Complex Exponential Sequence $e^{j\omega_0 n}$

$$x(n) = e^{j\omega_0 n} = \cos(\omega_0 n) + j\sin(\omega_0 n)$$

where $\omega_0 \in [-\pi, \pi]$ is the digital angular frequency (rad/sample). The real and imaginary parts are the discrete cosine and sine sequences respectively.

**Correspondence to analog frequency:**

Sampling the continuous-time complex exponential $e^{j\Omega_0 t}$ at rate $f_s = 1/T_s$ gives:

$$e^{j\Omega_0 t}\big|_{t=nT_s} = e^{j\Omega_0 T_s n} = e^{j\omega_0 n}, \qquad \omega_0 = \Omega_0 T_s = \frac{2\pi f_0}{f_s}$$

Higher analog frequencies map to larger $\omega_0$; lower analog frequencies map to smaller $\omega_0$. The digital frequency range $\omega_0 \in [-\pi, \pi]$ corresponds exactly to the analog Nyquist interval $f_0 \in [-f_s/2,\, f_s/2]$.

| $\omega_0$ | Analog frequency | Sequence behavior |
|---|---|---|
| $0$ | $0$ Hz (DC) | $x(n) = 1$ (constant) |
| $\pi/2$ | $f_s/4$ | Period of 4 samples |
| $\pi$ | $f_s/2$ (Nyquist) | $x(n) = (-1)^n$ (fastest oscillation) |

**Role as basis functions:**

Just as $e^{j\Omega t}$ is the building block of continuous-time Fourier analysis, $e^{j\omega_0 n}$ is the building block of the discrete-time Fourier transform. The transform itself is defined in §2.1.1: its forward form $X(e^{j\omega})=\sum_n x(n)e^{-j\omega n}$ is inverted by integrating these complex exponentials over one $2\pi$ period, and $X(e^{j\omega})$ is then the spectral weight — the amplitude and phase of each frequency component. So $e^{j\omega_0 n}$ plays in discrete time exactly the role $e^{j\Omega t}$ plays in continuous time:

| Analog domain | Digital domain |
|---|---|
| Basis function $e^{j\Omega t}$, $\Omega \in (-\infty, +\infty)$ | Basis function $e^{j\omega n}$, $\omega \in [-\pi, \pi]$ |
| Spectral weight $X_a(\Omega)$ | Spectral weight $X(e^{j\omega})$ |
| Frequency axis unbounded | Frequency axis folded into $[-\pi, \pi]$ |

**The root cause of aliasing:**

$e^{j\omega_0 n}$ is $2\pi$-periodic in $\omega_0$: $e^{j(\omega_0 + 2\pi)n} = e^{j\omega_0 n}$. So analog frequencies $f_0$ and $f_0+kf_s$ map to the same digital frequency and cannot be told apart after sampling (§1.3.1). This is why the anti-aliasing filter must cut off at $f_s/2$, that is $\omega=\pi$, before sampling.

### 1.4.5 From Impulses to Convolution: LTI Systems, Causality, and Stability

A system is **linear and time-invariant (LTI)** if two rules hold. Scaling and adding inputs scales and adds the outputs. Delaying the input only delays the output. The **impulse response** $h(n)$ is the output when the input is $\delta(n)$.

Write the input as weighted, shifted impulses (§1.4.1). Each term $x(k)\delta(n-k)$ produces $x(k)h(n-k)$. Adding them gives the **convolution sum**:

$$\boxed{y(n)=\sum_{k} x(k)\,h(n-k)=x(n)\ast h(n)}$$

If $x(n)$ has length $L_x$ and $h(n)$ has length $L_h$, then $y(n)$ has length $L_x+L_h-1$. §1.4.6 applies this sum to multipath propagation in the sea.

**Causality.** The output never depends on future inputs. For an LTI system this holds if and only if

$$h(n)=0 \quad\text{for } n<0.$$

**BIBO stability.** Every bounded input gives a bounded output. For an LTI system this holds if and only if

$$\sum_n \lvert h(n)\rvert<\infty.$$

For example, $h(n)=\alpha^n u(n)$ (§1.4.3) is causal, and it is stable exactly when $\lvert\alpha\rvert<1$. §3.0.2 derives these results in full and links stability to pole locations.

### 1.4.6 Multipath Propagation as a Convolution

<a id="sym-multipath"></a>§1.1.4 described how a sound reaches the hydrophone several times: along the direct path, and after reflections from the sea surface and the seabed. The convolution sum of §1.4.5 turns this description into a model. Assume for now that each path's extra delay is a whole number of samples. A path that arrives $l$ samples late contributes the copy $x(n-l)$, scaled by that path's gain, and the hydrophone adds the copies and the ambient noise:

$$y(n) = \underbrace{h(0)x(n)}_{\text{delay }0} + \underbrace{h(1)x(n-1)}_{\text{delay }1\text{ sample}} + \underbrace{h(2)x(n-2)}_{\text{delay }2\text{ samples}} + \cdots + w(n)$$

or, more compactly,

$$y(n) = \sum_l h(l)\,x(n-l) + w(n) = h(n) \ast x(n) + w(n).$$

This is the convolution sum of §1.4.5 with noise added. It applies because, over the duration of a ping, the sea behaves as an LTI system. The pressures arriving along different paths add, which is linearity. Source, receiver and sea surface hardly move during the ping, so a ping sent a little later takes the same paths, which is time invariance.

The impulse response $h(n)$ packages the path delays and gains: $h(l)$ is the gain of the path that arrives $l$ samples late, negative when a surface reflection has inverted it. $w(n)$ is the additive ambient noise of the sea. The number of significant taps is denoted by $L$, and the channel's **delay spread** is roughly the time span over which those taps are nonzero. The guiding question's $h(n)=[1,0.5]$ is the smallest example: a direct path plus one seabed reflection arriving one sample later.

The figure below places the model in the water column. The upper panel shows the paths; the lower panel shows the sum the hydrophone records and the samples taken from it. Move the seabed depth $d$ or the sampling rate $f_s$. Play sends a marker along each path at the speed of sound, so the arrivals reach the hydrophone in the order the path lengths dictate.

{% include figures/multipath-echoes.html %}

#### How to Interpret a Multipath Channel Tap?

The word **tap** comes from the **tapped-delay-line** way of computing the sum above. The input passes through a chain of one-sample delays, and a branch is "tapped" at each delay position. The branch at index $l$ carries the delayed sample $x(n-l)$ and is weighted by the channel coefficient $h(l)$; the branches are then added. A filter built this way, with finitely many taps, is an FIR filter, studied in Part III.

Therefore, the $l$-th channel tap means

$$\boxed{\text{tap }l=\text{the channel coefficient associated with a delay of }l\text{ samples}.}$$

If the sampling period is $T_s$, the delay represented by tap $l$ is

$$\boxed{\tau_l=lT_s.}$$

For example, at $f_s=8\,\text{kHz}$ the sampling period is $T_s=0.125\,\text{ms}$, so tap $l=4$ represents a delay of $0.5\,\text{ms}$. Sound travels at about $1500\,\text{m/s}$ in sea water, so a seabed reflection whose path is $3\,\text{m}$ longer than the direct path arrives $2\,\text{ms}$ later, at tap $l=16$.

For reconnaissance, multipath matters twice. An intercepted ping arrives as several overlapping copies, one per tap, so its measured duration and shape are those of $x\ast h$, not of the emitted pulse. And a line in the radiated-noise spectrum is scaled by the channel's frequency response at that frequency, so its received level depends on the propagation paths as well as on the target. Part III studies the frequency response.

The tap picture rests on the assumption made at the start of this section, that every path delay is a whole number of samples. Real delays are not. §1.4.7 shows where the taps come from in general.

### 1.4.7 Extension: From Physical Paths to Taps

This section is optional reading. It answers the question that §1.4.6 set aside: where do the numbers $h(l)$ come from when the path delays are not whole numbers of samples? It uses the sampling chain of §1.3.1 and the impulse of §1.4.1. Follow one transmission through the channel and into the receiver.

*Step 1: the physical channel.* Path $p$ delivers a copy of the signal after a delay $\tau_p$, scaled by a gain $c_p$. The gain is a real number. Its size is the attenuation along the path. Its sign records the reflections: the sea surface inverts the pressure, so a path that bounces off the surface an odd number of times has $c_p<0$. Delays are continuous; nothing forces $\tau_p$ to be a multiple of $T_s$. As a continuous-time impulse response, the channel is a set of spikes:

$$h(\tau)=\sum_p c_p\,\delta(\tau-\tau_p).$$

Here $\delta(\tau)$ is the continuous-time counterpart of the unit impulse $\delta(n)$ of §1.4.1: a spike at $\tau=0$ with zero width and unit area. So $c_p\,\delta(\tau-\tau_p)$ is an arrival of strength $c_p$ at delay $\tau_p$.

*Step 2: the receiver band-limits.* The spikes in $h(\tau)$ are never observed directly, because the signal is band-limited at both ends. The source emits a pulse of finite bandwidth, and a receiver that samples at $f_s$ must low-pass filter to below $f_s/2$ before sampling, with the anti-aliasing filter of §1.3.1; otherwise sampling would alias.

Define $g(\tau)$ as **what the receiver would observe if the channel were a single perfect path**, with gain $1$ and delay $0$. It is the emitted pulse after it has passed through the receive filter, so it is the end-to-end response of source and receiver alone, with no channel in between. Because the receive filter passes only frequencies below $f_s/2$, its output cannot change faster than about once per $1/f_s=T_s$. So $g(\tau)$ is a single pulse, peaked at $\tau=0$ and about one sample period wide, instead of a spike.

A real channel delivers several paths. Path $p$ is the perfect path scaled by $c_p$ and delayed by $\tau_p$, so it produces the same pulse, scaled and shifted: $c_p\,g(\tau-\tau_p)$. The receiver observes the sum of these pulses:

$$h_g(\tau)=\sum_p c_p\,g(\tau-\tau_p).$$

In words: every spike of $h(\tau)$ is replaced by a copy of the pulse $g$, centred on that spike's delay.

For an ideal low-pass filter with cutoff $f_s/2$, the pulse is $g(\tau)=\operatorname{sinc}(\tau/T_s)$, with $\operatorname{sinc}(u)=\sin(\pi u)/(\pi u)$. This is a standard result: the impulse response of an ideal low-pass filter is a sinc. Its discrete-time version is the starting point of FIR window design in §3.3.2. It equals $1$ at $u=0$ and $0$ at every other integer. Practical systems use smoother pulses, such as the raised cosine, with the same width and shorter tails.

The figure below takes these steps one at a time, using the three arrivals of the demonstration further down. *Spikes*: the water alone gives $h(\tau)$. *Pulse $g$*: a single perfect path seen through the receive filter. *Replace*: the same filter turns each spike into $c_p\,g(\tau-\tau_p)$. *Sum*: the hydrophone records $h_g(\tau)$. *Sample*: the taps $h(l)$ (Step 3 below). Path C is inverted by its surface bounce ($c_C<0$), so the copies can be seen adding and cancelling on one axis. Lower $f_s$ to widen $g$ and make the copies overlap.

{% include figures/spike-to-pulse.html %}

*Step 3: the receiver samples.* The taps are the samples of this spread-out response at $\tau=lT_s$:

$$\boxed{h(l)=h_g(lT_s)=\sum_p c_p\,g(lT_s-\tau_p)=\sum_p c_p\operatorname{sinc}\!\left(l-\frac{\tau_p}{T_s}\right).}$$

This is the exact discrete-time channel. Nothing in the receiver assigns paths to taps. Every tap is simply a sample, and every path contributes to every tap, by the value $g$ takes at that distance.

*Step 4: the nearest-bin approximation.* Because $g$ is sharply peaked, a path puts most of its weight on the sample nearest to it. Measure the delay in samples, $\tau_p/T_s$. In the demonstration below, path B has $\tau_p=0.55\,\text{ms}$ and $T_s=0.25\,\text{ms}$ ($f_s=4\,\text{kHz}$), so $\tau_p/T_s=2.2$, and its weights on the nearby taps are

| tap $l$ | $1$ | $2$ | $3$ |
|---|---|---|---|
| $\operatorname{sinc}(l-2.2)$ | $-0.16$ | $\mathbf{0.94}$ | $0.23$ |

with less than $0.11$ on every other tap. Keeping only the largest term credits the whole path to tap $2$:

$$l_p\approx \operatorname{round}\!\left(\frac{\tau_p}{T_s}\right).$$

This rounding is a simplification made when writing the model, not an operation performed by the receiver. Under it, tap $l$ collects every path whose delay falls in the interval $\big[(l-\tfrac12)T_s,\,(l+\tfrac12)T_s\big)$, called a **delay bin**, and their gains add:

$$\boxed{h(l)\approx\sum_{p:\,l_p=l} c_p}.$$

The subscript $p:\,l_p=l$ reads "over all paths $p$ whose rounded delay $l_p$ equals $l$". A tap that no path rounds into is zero.

The approximation is good when $\tau_p/T_s$ is close to an integer and worst halfway between. At $\tau_p/T_s=2.5$, $\operatorname{sinc}(\pm0.5)\approx0.64$, so the path appears equally in taps $2$ and $3$, and rounding to either one is wrong.

*Step 5: resolution.* Two paths whose delays differ by much less than $T_s$ produce almost the same samples. The receiver cannot tell them apart; it sees one tap whose gain is the sum of theirs. Depending on their signs the sum can be larger than either path (reinforcement, same sign) or nearly zero (cancellation, opposite signs, for example when one of the two paths has an extra surface bounce). Raising $f_s$ shrinks $T_s$, narrows the pulse $g$, and eventually separates them. One tap may therefore contain a direct path, one reflected path, or the combined contribution of several nearly coincident paths. The most precise interpretation is:

> A channel tap is one **resolvable discrete-delay component** of the sampled channel impulse response.

**Reading the demonstration.** The figure below puts these steps into a reconnaissance scenario. A hydrophone moored a few metres above the seabed intercepts a sonar ping from a nearby source. The ping arrives three times: A along the direct path, B after one reflection from the seabed, and C after a second reflection from the sea surface, which inverts it. At a sound speed of about $1500\,\text{m/s}$, B's delay of $0.55\,\text{ms}$ means its path is about $0.8\,\text{m}$ longer than A's, and C's delay of $1.30\,\text{ms}$ means about $2\,\text{m}$ longer. Path differences this small are typical when source and receiver are both close to a reflecting boundary. The receiver low-pass filters the hydrophone voltage to below $f_s/2$ and samples it at a few kHz, set by the $f_s$ slider. The slider beside each path sets its gain $c_p$, positive or negative.

The figure answers the question a reconnaissance analyst faces: at this sampling rate, which arrivals can be told apart, and which merge into a single tap? It matters because merged arrivals distort the measured arrival time and duration of the intercepted pulse. All three steps are drawn on one shared delay axis.

- **Upper half (step 1).** The physical paths A, B and C are spikes at their delays $\tau_p$, with height $c_p$ (downward when $c_p<0$). Each is labelled with its delay in samples, $\tau_p/T_s$.
- **Lower half.** The taps $h(l)$, each drawn directly below its delay $lT_s$. The **model** switch chooses how they are computed:
  - *band-limited sampling* (steps 2–3). The grey curve is $h_g(\tau)$; the taps are its samples, at the vertical hairlines.
  - *nearest bin* (step 4). The hairlines are the bin edges, and each path's dashed guide shows the bin it is rounded into.
- **Table.** Each tap's value and the paths that make it up. Under band-limited sampling, each contributing path is listed as $c_p\times\operatorname{sinc}(l-\tau_p/T_s)$.
- **Bottom.** The tapped delay line that computes $y(n)=\sum_l h(l)x(n-l)+w(n)$ from these taps.

Things to try:

1. **Half-sample delay.** Path B sits at $\tau_p/T_s=2.5$. Under band-limited sampling it splits evenly between taps $2$ and $3$. Switch to *nearest bin* to see what the approximation discards.
2. **Constructive merge** and **Destructive merge.** B and C are $0.05\,\text{ms}$ apart, far less than $T_s=0.25\,\text{ms}$, so they share tap $2$. With equal signs the tap grows ($0.6+0.3=0.9$). With opposite signs, as when C has one more surface bounce than B, it vanishes ($0.6-0.6=0$).
3. **Raise $f_s$** in either merge preset. At $f_s=6\,\text{kHz}$, B and C fall into different bins ($3$ and $4$). At $7\,\text{kHz}$ they round into one bin again. That is an artefact of rounding: under band-limited sampling the two pulses pull apart gradually as $f_s$ grows.

{% include figures/multipath-taps.html %}

---

### Answer to the Guiding Question

**Question.** $f_s=8\,\text{kHz}$, echo duration $3.25\,\text{ms}$, $x(n)=[2,1,-1]$, $h(n)=[1,0.5]$. (1) How many samples cover the echo? (2) What is $y(n)$, and where is its peak? (3) Is the path causal and BIBO stable?

**(1) Number of samples.** The sampling interval is $T_s=1/8000=0.125\,\text{ms}$, so the echo occupies

$$N=f_sT=8000(3.25\times10^{-3})=26$$

samples.

**(2) Output sequence.** For an LTI path the output is the convolution $y=x\ast h$ (§1.4.5, §1.4.6). Its length is $3+2-1=4$. With samples outside the stated support equal to zero,

$$
\begin{aligned}
y(0)&=2(1)=2,\\
y(1)&=1(1)+2(0.5)=2,\\
y(2)&=(-1)(1)+1(0.5)=-0.5,\\
y(3)&=(-1)(0.5)=-0.5.
\end{aligned}
$$

Thus $y(n)=[2,2,-0.5,-0.5]$. The peak value $2$ occurs at both $n=0$ and $n=1$, that is, at $0$ and $0.125\,\text{ms}$.

**(3) Causality and stability.** The path is causal because $h(n)=0$ for $n<0$. It is BIBO stable because its impulse response is absolutely summable:

$$\sum_n|h(n)|=1+0.5=1.5<\infty.$$

**Numerically, the useful record contains $26$ samples, the two-path output is $[2,2,-0.5,-0.5]$, the peak is $2$ at samples $0$ and $1$, and the system is causal and stable.**

---

**Part I: Digital Signals and DSP Overview**

- <a href="#11-basic-types-and-examples-of-digital-signals" style="color: #a0a0a0;">1.1 Basic Types and Examples of Digital Signals</a>
- <a href="#12-applications-of-digital-signal-processing" style="color: #a0a0a0;">1.2 Applications of Digital Signal Processing</a>
- <a href="#13-general-digital-signal-processing-system" style="color: #a0a0a0;">1.3 General Digital Signal Processing System</a>
- <a href="#14-elementary-sequences-fundamental-building-blocks" style="color: #a0a0a0;">1.4 Elementary Sequences (Fundamental Building Blocks)</a>
- [1.5 The Two Fundamental Problems of DSP](#15-the-two-fundamental-problems-of-dsp)

---

## 1.5 The Two Fundamental Problems of DSP

Part I has followed a hydrophone signal into the receiver. §1.3 sampled it without aliasing. §1.4 described the samples as sequences and a propagation path as an LTI system, and that was enough to answer the guiding question. All of this worked with the samples in time.

What remains is the digital processing block of §1.3.1, where the samples $x(n)$ become $y(n)$ and then detections and estimates. Working in that block raises two questions, and together they organise the rest of this chapter.

The first question is about the signal. Written as numbers in time, a record of hydrophone samples hides most of what an analyst wants to know, such as whether the propeller lines of §1.1.4 are present and at which frequencies. A transform answers this by describing the same sequence in another domain. The z-transform describes sequences and systems in the complex plane. Evaluated on the unit circle, it becomes the DTFT, the spectrum of the sequence. Sampled at $N$ frequencies, the DTFT becomes the DFT, which a computer can evaluate, and evaluate quickly with the FFT. Part II develops these transforms.

The second question is about the system. Once we know what a signal contains, we want a system that changes it in a chosen way, for example a filter that keeps the band around a target's lines and suppresses the noise elsewhere. Such a system can be described by its difference equation, its impulse response or its frequency response, and it is built either as an FIR or as an IIR filter. Part III covers these descriptions and the design of both filter types, and Part IV studies the special sequences and filters that later chapters rely on: allpass, minimum-phase, linear-phase and positive semi-definite.

The two questions are also the two pillars of an undergraduate DSP course. The tree below maps what the rest of this chapter reviews:

<div class="course-tree">
  <div class="tree-root">Undergraduate DSP</div>
  <ul>
    <li>
      <span class="branch">Transforms</span>
      <ul>
        <li>DTFT <span class="note">— spectrum of infinite-length sequences</span></li>
        <li>z-Transform <span class="note">— generalization to the complex plane</span></li>
        <li>DFT <span class="note">— finite-length, numerical computation</span></li>
        <li>FFT <span class="note">— fast algorithm for the DFT</span></li>
      </ul>
    </li>
    <li>
      <span class="branch">Filters</span>
      <ul>
        <li>FIR filter structures and design</li>
        <li>IIR filter structures and design</li>
        <li>Special filter classes (allpass, minimum-phase, linear-phase)</li>
      </ul>
    </li>
  </ul>
</div>

This chapter reviews these foundations as preparation for the **stochastic signal processing** topics in subsequent chapters. The emphasis shifts from deterministic signals to **random signals** — signals characterized by statistical properties (mean, autocorrelation, power spectrum) rather than exact waveforms.

---

# Part II: Transforms for Discrete-Time Signals

---

### Guiding Question

A passive hydrophone sampled at $f_s=8\,\text{kHz}$ captures eight noise-free samples of a propeller tone,

$$x(n)=2\cos\!\left(\frac{\pi}{2}n\right),\qquad 0\le n\le7.$$

Which two 8-point DFT bins contain the tone, what are their complex DFT values, and what physical frequencies do they represent? If an onboard processor computes the spectrum with a radix-2 FFT, how many complex multiplications are required instead of direct DFT evaluation, and what is the numerical reduction factor?

Part I can describe and process the samples in time, but it cannot expose their frequency bins or explain the computational advantage of the FFT. Those are the transform tools developed in Part II.

---

> 📖 Textbook §2.2 (Transform-Domain Representation, §2.2.1–§2.2.4)

---

**Part II: Transforms for Discrete-Time Signals**

- [2.1 Discrete-Time Fourier Transform (DTFT)](#21-discrete-time-fourier-transform-dtft)
- <a href="#22-z-transform" style="color: #a0a0a0;">2.2 z-Transform</a>
- <a href="#23-discrete-fourier-transform-dft" style="color: #a0a0a0;">2.3 Discrete Fourier Transform (DFT)</a>
- <a href="#24-fast-fourier-transform-fft" style="color: #a0a0a0;">2.4 Fast Fourier Transform (FFT)</a>

---

## 2.1 Discrete-Time Fourier Transform (DTFT)

### 2.1.1 Definition and Physical Meaning

The **DTFT** transforms a discrete-time sequence $x(n)$ into a continuous function of frequency $\omega$:

$$\boxed{X(e^{j\omega}) = \sum_{n=-\infty}^{\infty} x(n)\, e^{-j\omega n}} \qquad \text{(Forward Transform)}$$

$$\boxed{x(n) = \frac{1}{2\pi} \int_{-\pi}^{\pi} X(e^{j\omega})\, e^{j\omega n}\, d\omega} \qquad \text{(Inverse Transform)}$$

**Why does this integral reconstruct $x(n)$?** The inverse formula is not a second definition; it is a consequence of the forward one. Start from the inverse and substitute the forward definition $X(e^{j\omega})=\sum_{k}x(k)e^{-j\omega k}$ inside the integral. Because the sum converges absolutely inside the ROC, the sum and the integral can be swapped, and the $e^{j\omega n}$ factor is independent of $k$, so it comes along:

$$x(n)
= \frac{1}{2\pi}\int_{-\pi}^{\pi} X(e^{j\omega})\, e^{j\omega n}\, d\omega
= \frac{1}{2\pi}\sum_{k} x(k) \int_{-\pi}^{\pi} e^{j\omega(n-k)}\, d\omega.$$

The remaining step is to evaluate the inner integral $\int_{-\pi}^{\pi} e^{j\omega(n-k)}\, d\omega$, which is the **orthogonality of complex exponentials over one $2\pi$ period**. When $n=k$ the integrand is $1$, so the integral is $2\pi$. When $n\neq k$ it is a complex exponential running through a whole number of cycles over a full period, and the positive and negative lobes cancel, giving $0$. In one line,

$$\frac{1}{2\pi}\int_{-\pi}^{\pi} e^{j\omega(n-k)}\, d\omega
= \begin{cases} 1, & n = k \\ 0, & n \neq k \end{cases}$$

which is exactly the **sifting property of the impulse** of §1.4.1 in the frequency domain. Substituting this back into the previous line, only the $k=n$ term survives the sum and the rest vanish:

$$x(n)
= \frac{1}{2\pi}\sum_{k} x(k) \int_{-\pi}^{\pi} e^{j\omega(n-k)}\, d\omega
= \sum_{k} x(k)\,\delta_{n,k}
= x(n).$$

So the forward and inverse transforms are consistent by construction: starting from the inverse $x(n)=\frac{1}{2\pi}\int_{-\pi}^{\pi} X(e^{j\omega})e^{j\omega n}\,d\omega$ and substituting the forward definition of $X(e^{j\omega})$ returns $x(n)$, and $e^{j\omega n}$ is the basis whose weights are $X(e^{j\omega})$.

**Physical meaning — DTFT as z-transform on the unit circle**:

The z-transform is $X(z) = \sum_{n=-\infty}^{\infty} x(n) z^{-n}$. Setting $z = e^{j\omega}$ (i.e., evaluating on the unit circle $\lvert z\rvert = 1$):

$$X(e^{j\omega}) = X(z)\big\rvert_{z = e^{j\omega}}$$

The DTFT exists when the ROC (Region of Convergence) of $X(z)$ includes the unit circle.

*Note: The DTFT is obtained by evaluating the Z-transform on the unit circle ($z = e^{j\omega}$, $\lvert z\rvert = 1$). The ROC is the region in the complex $z$-plane where the Z-transform sum $\sum_n x(n)z^{-n}$ converges to a finite value. A **pole** is a value of $z$ at which $X(z) \to \infty$ (denominator of the rational $X(z)$ equals zero); the ROC therefore never contains any pole. For a causal stable system, all poles lie strictly inside the unit circle, so the ROC extends outward from the outermost pole and includes the unit circle — hence the DTFT exists. If any pole lies on or outside the unit circle, the ROC excludes the unit circle and the DTFT does not exist.*

**Key structural properties**:
- $X(e^{j\omega})$ is **$2\pi$-periodic**: $X(e^{j(\omega+2\pi)}) = X(e^{j\omega})$
- For real $x(n)$: $X(e^{-j\omega}) = X^{\ast}(e^{j\omega})$ — conjugate symmetry, so the magnitude spectrum is even and the phase spectrum is odd

### 2.1.2 Main Properties of the DTFT

| Property | Time Domain | $\leftrightarrow$ | Frequency Domain |
|----------|-------------|---|-----------------|
| Linearity | $ax(n) + by(n)$ | $\leftrightarrow$ | $aX(e^{j\omega}) + bY(e^{j\omega})$ |
| Time shift | $x(n - n_0)$ | $\leftrightarrow$ | $e^{-j\omega n_0} X(e^{j\omega})$ |
| Frequency shift | $e^{j\omega_0 n} x(n)$ | $\leftrightarrow$ | $X(e^{j(\omega - \omega_0)})$ |
| Modulation | $x(n)\cos\omega_0 n$ | $\leftrightarrow$ | $\frac{1}{2}[X(e^{j(\omega-\omega_0)}) + X(e^{j(\omega+\omega_0)})]$ |
| Conjugate | $x^{\ast}(n)$ | $\leftrightarrow$ | $X^{\ast}(e^{-j\omega})$ |
| Time reversal | $x(-n)$ | $\leftrightarrow$ | $X(e^{-j\omega})$ |
| Convolution | $x(n) \ast y(n)$ | $\leftrightarrow$ | $X(e^{j\omega})Y(e^{j\omega})$ |
| Correlation | $\sum_k x(k)y^{\ast}(k-n)$ | $\leftrightarrow$ | $X(e^{j\omega})Y^{\ast}(e^{j\omega})$ |
| Multiplication | $x(n)y(n)$ | $\leftrightarrow$ | $\frac{1}{2\pi}\int_{-\pi}^{\pi} X(e^{j\theta})Y(e^{j(\omega-\theta)})d\theta$ |
| Frequency differentiation | $n\cdot x(n)$ | $\leftrightarrow$ | $j\dfrac{d}{d\omega}X(e^{j\omega})$ |
| Parseval's theorem | $\sum_{n} x(n)y^{\ast}(n)$ | $=$ | $\frac{1}{2\pi}\int_{-\pi}^{\pi} X(e^{j\omega})Y^{\ast}(e^{j\omega})d\omega$ |

**Energy form of Parseval's theorem** (setting $y = x$):

$$\sum_{n=-\infty}^{\infty} \lvert x(n)\rvert^2 = \frac{1}{2\pi}\int_{-\pi}^{\pi} \lvert X(e^{j\omega})\rvert^2\, d\omega$$

Total energy is preserved between the time and frequency domains.

> ![Figure 2.1](<./CourseADSP2026/Fig/Chapter_1/fig_2_1.png>)
>
> *Figure 2.1: Frequency-domain view of an LTI system: the output spectrum equals the input spectrum multiplied point-wise by the system frequency response $H(e^{j\omega})$.  
> **Top (aperiodic input):** $Y(e^{j\omega}) = X(e^{j\omega})\cdot H(e^{j\omega})$ — continuous DTFT spectra.  
> **Bottom (periodic input):** $Y_k = X_k\cdot H(e^{j\omega_k})$ — discrete Fourier series (DFS) coefficients evaluated at $\omega_k = 2\pi k/N$.*

---

**Part II: Transforms for Discrete-Time Signals**

- <a href="#21-discrete-time-fourier-transform-dtft" style="color: #a0a0a0;">2.1 Discrete-Time Fourier Transform (DTFT)</a>
- [2.2 z-Transform](#22-z-transform)
- <a href="#23-discrete-fourier-transform-dft" style="color: #a0a0a0;">2.3 Discrete Fourier Transform (DFT)</a>
- <a href="#24-fast-fourier-transform-fft" style="color: #a0a0a0;">2.4 Fast Fourier Transform (FFT)</a>

---

## 2.2 z-Transform

### 2.2.1 Definition and Region of Convergence

The **z-transform** generalizes the DTFT to the complex plane:

$$\boxed{X(z) = \sum_{n=-\infty}^{\infty} x(n)\, z^{-n}, \quad z \in \mathbb{C}}$$

The **Region of Convergence (ROC)** is the set of $z$ values for which the sum converges absolutely:

$$\text{ROC} = \lbrace z \in \mathbb{C} : \sum_{n=-\infty}^{\infty} \lvert x(n)\rvert\, \lvert z\rvert^{-n} \lt \infty \rbrace$$

The ROC takes the form of an annulus $r_1 \lt \lvert z\rvert \lt r_2$ (two-sided sequences), $\lvert z\rvert \gt r_1$ (right-sided/causal), or $\lvert z\rvert \lt r_2$ (left-sided).

**Inverse z-transform** via contour integration:

$$x(n) = \frac{1}{2\pi j} \oint_C X(z) z^{n-1}\, dz$$

where $C$ is a counterclockwise contour within the ROC. In practice, inverse z-transforms are computed via **partial fraction expansion**.

> **Not in the ROC is not the same as a pole.** The defining sum $\sum_n x(n)z^{-n}$ either converges (the point is in the ROC) or it does not (the point is outside the ROC). A **pole** is a stronger statement: it is a value $z_0$ at which $X(z)\to\infty$, which for a rational $X(z)$ means the denominator is zero at $z_0$. Every pole lies outside the open ROC, but the converse is false — most points outside the ROC are not poles, even some where the sum itself diverges to infinity.
>
> Take $x(n)=\alpha^n u(n)$, whose z-transform is $X(z)=\frac{1}{1-\alpha z^{-1}}=\frac{z}{z-\alpha}$ with ROC $\lvert z\rvert>\lvert\alpha\rvert$ (§1.4.3). The table below evaluates three points outside the ROC. Only one of them is a pole:
>
> | Point $z$ | Sum $\sum_{n=0}^{\infty}(\alpha/z)^n$ | Closed form $\frac{1}{1-\alpha z^{-1}}$ | Pole? |
> |---|---|---|---|
> | $z=\alpha$ | $\sum 1^n\to\infty$ | $\to\infty$ (denominator $0$) | **Yes** |
> | $z=\alpha/2$ | $\sum 2^n\to\infty$ | $=-1$ (finite, denominator $-\alpha/2\neq 0$) | No |
> | $z=-\alpha$ | $\sum (-1)^n$ oscillates, no limit | $=1/2$ (finite, denominator $-2\alpha\neq 0$) | No |
>
> The first row is the genuine pole: the denominator vanishes, and both the sum and the closed form blow up. The second row is the trap: the sum diverges **to infinity**, just like at the pole, yet the point is **not** a pole — the closed form is finite there, and outside the ROC it is only the **continued closed form** of $X(z)$, not the z-transform's value. The third row shows a third kind of non-convergence (oscillation), also outside the ROC and also not a pole.
>
> The rule to keep: **a pole must send the closed form $X(z)\to\infty$ (denominator zero); the sum diverging — even to infinity — does not by itself make a pole.** This is why a rational $X(z)$ has only finitely many isolated poles (the roots of one polynomial), and why the unit circle cannot be "all poles" — the circle is a continuum, the pole set is finite.

### 2.2.2 Main Properties of the z-Transform

| Property | Time Sequence | $\leftrightarrow$ | z-Transform | ROC |
|----------|--------------|---|-------------|-----|
| Linearity | $ax(n)+by(n)$ | $\leftrightarrow$ | $aX(z)+bY(z)$ | At least $\text{ROC}_x \cap \text{ROC}_y$ |
| Time shift | $x(n-K)$ | $\leftrightarrow$ | $z^{-K}X(z)$ | $\text{ROC}_x$ (modified at $z=0,\infty$) |
| z-domain scaling | $\alpha^n x(n)$ | $\leftrightarrow$ | $X(z/\alpha)$ | $\lvert\alpha\rvert\,r_1 \lt \lvert z\rvert \lt \lvert\alpha\rvert\,r_2$ |
| Conjugate | $x^{\ast}(n)$ | $\leftrightarrow$ | $X^{\ast}(z^{\ast})$ | $\text{ROC}_x$ |
| Time reversal | $x(-n)$ | $\leftrightarrow$ | $X(1/z)$ | $1/r_2 \lt \lvert z\rvert \lt 1/r_1$ |
| Convolution | $x(n)\ast y(n)$ | $\leftrightarrow$ | $X(z)Y(z)$ | At least $\text{ROC}_x \cap \text{ROC}_y$ |
| Correlation | $r_{xy}(n) = x(n)\ast y(-n)$ | $\leftrightarrow$ | $X(z)Y(z^{-1})$ | — |
| z-domain differentiation | $n\cdot x(n)$ | $\leftrightarrow$ | $-z\dfrac{d}{dz}X(z)$ | $\text{ROC}_x$ |
| Initial value | $x(0)$, causal $x$ | — | $\lim_{z\to\infty} X(z)$ | — |
| Parseval | $\sum_n x(n)y^\ast(n)$ | $=$ | $\frac{1}{2\pi j}\oint X(v)Y^\ast(1/v^\ast)v^{-1}\,dv$ | — |

### 2.2.3 Common z-Transform Pairs

| Sequence $x(n)$ | z-Transform $X(z)$ | ROC |
|-----------------|-------------------|-----|
| $\delta(n)$ | $1$ | All $z$ |
| $u(n)$ (unit step, see §1.4.2) | $\dfrac{1}{1-z^{-1}}$ | $\lvert z\rvert \gt 1$ |
| $\alpha^n u(n)$ | $\dfrac{1}{1-\alpha z^{-1}}$ | $\lvert z\rvert \gt \lvert\alpha\rvert$ |
| $-\alpha^n u(-n-1)$ | $\dfrac{1}{1-\alpha z^{-1}}$ | $\lvert z\rvert \lt \lvert\alpha\rvert$ |
| $n\alpha^n u(n)$ | $\dfrac{\alpha z^{-1}}{(1-\alpha z^{-1})^2}$ | $\lvert z\rvert \gt \lvert\alpha\rvert$ |
| $r^n \cos(\omega_0 n) u(n)$ | $\dfrac{1-r\cos\omega_0\, z^{-1}}{1-2r\cos\omega_0\, z^{-1}+r^2z^{-2}}$ | $\lvert z\rvert \gt r$ |
| $r^n \sin(\omega_0 n) u(n)$ | $\dfrac{r\sin\omega_0\, z^{-1}}{1-2r\cos\omega_0\, z^{-1}+r^2z^{-2}}$ | $\lvert z\rvert \gt r$ |
| $\alpha^n u(n) - \alpha^n u(n-N)$ | $\dfrac{1-\alpha^N z^{-N}}{1-\alpha z^{-1}}$ | $\lvert z\rvert \gt 0$ |
| $\alpha^{\lvert n\rvert}$ | $\dfrac{1-\alpha^2}{(1-\alpha z^{-1})(1-\alpha z)}$ | $\lvert\alpha\rvert \lt \lvert z\rvert \lt 1/\lvert\alpha\rvert$ |

### 2.2.4 Relationship Between the z-Transform and the Laplace Transform

The z-transform is the **discrete-time counterpart** of the Laplace transform. The correspondence is established through the sampling relationship $z = e^{sT_s}$:

$$s = \sigma + j\Omega \xrightarrow{z = e^{sT_s}} z = e^{\sigma T_s}\, e^{j\Omega T_s} = r\, e^{j\omega}$$

where each variable carries a distinct physical meaning:

- $s = \sigma + j\Omega$ is the **complex frequency variable** of the Laplace transform ($s \in \mathbb{C}$), whose real and imaginary parts are independent:
  - $\sigma = \mathrm{Re}(s)$: the **damping factor** (units: Np/s). $\sigma < 0$ → exponentially decaying signal; $\sigma > 0$ → exponentially growing signal; $\sigma = 0$ → pure sinusoid (sustained oscillation).
  - $\Omega = \mathrm{Im}(s)$: the **analog angular frequency** (units: rad/s), i.e., the rate of oscillation in continuous time.

- $T_s$: the **sampling period** (units: s/sample). Its reciprocal $f_s = 1/T_s$ is the **sampling rate** (units: Hz = samples/s).

- $z = r\,e^{j\omega}$ is the **complex frequency variable** of the z-transform ($z \in \mathbb{C}$), expressed in polar form:
  - $r = \lvert z\rvert = e^{\sigma T_s}$: the **magnitude** of $z$, encoding the growth/decay rate after sampling. $r < 1$ (inside the unit circle) $\leftrightarrow$ $\sigma < 0$ (stable); $r > 1$ (outside) $\leftrightarrow$ $\sigma > 0$ (unstable); $r = 1$ (on the unit circle) $\leftrightarrow$ $\sigma = 0$ (marginally stable, pure sinusoidal response).
  - $\omega = \angle z = \Omega T_s = \Omega / f_s$: the **digital angular frequency** (units: rad/sample), the discrete-time counterpart of $\Omega$. It is obtained by normalizing $\Omega$ by the sampling period; it is $2\pi$-periodic by construction, with $\omega \in [-\pi, \pi]$ corresponding to the analog band $\Omega \in [-\pi/T_s,\, \pi/T_s]$ (rad/s), or equivalently $f \in [-f_s/2,\, f_s/2]$ (Hz) (one full traversal of the Nyquist interval).

**Key correspondences**:

| Laplace / s-domain | z-Transform / z-domain |
|-------------------|----------------------|
| Left half-plane ($\sigma \lt 0$) | Interior of unit circle ($\lvert z\rvert \lt 1$) |
| Right half-plane ($\sigma \gt 0$) | Exterior of unit circle ($\lvert z\rvert \gt 1$) |
| Imaginary axis ($\sigma = 0$, $s = j\Omega$) | Unit circle ($\lvert z\rvert = 1$) |
| Stable causal: poles in left half-plane | Stable causal: poles inside unit circle |
| Analog frequency $\Omega$ (rad/s) | Digital frequency $\omega = \Omega T_s$ (rad/sample) |

**Frequency mapping**: As $\Omega$ traverses $[-\pi/T_s,\; \pi/T_s]$ (rad/s), equivalently as analog cyclic frequency $f$ traverses $[-f_s/2,\; f_s/2]$ (Hz), the digital frequency $\omega = \Omega T_s$ completes one full traversal of $[-\pi, \pi]$ — one loop around the unit circle. This mapping is the theoretical basis of the **bilinear z-transform** and **impulse invariance** methods for IIR filter design.

> ![Figure 2.2](<./CourseADSP2026/Fig/Chapter_1/fig_2_2.jpg>)
>
> *Figure 2.2: s-plane to z-plane mapping via $z = e^{sT_s}$.*

---

**Part II: Transforms for Discrete-Time Signals**

- <a href="#21-discrete-time-fourier-transform-dtft" style="color: #a0a0a0;">2.1 Discrete-Time Fourier Transform (DTFT)</a>
- <a href="#22-z-transform" style="color: #a0a0a0;">2.2 z-Transform</a>
- [2.3 Discrete Fourier Transform (DFT)](#23-discrete-fourier-transform-dft)
- <a href="#24-fast-fourier-transform-fft" style="color: #a0a0a0;">2.4 Fast Fourier Transform (FFT)</a>

---

## 2.3 Discrete Fourier Transform (DFT)

### 2.3.1 From DTFT to DFT: Uniform Frequency Sampling

The DTFT $X(e^{j\omega})$ is continuous in $\omega \in [-\pi, \pi]$. For numerical computation, we sample it at $N$ equally spaced frequencies:

$$\omega_k = \frac{2\pi k}{N}, \quad k = 0, 1, \ldots, N-1$$

This yields the **DFT**:

$$\boxed{X(k) = \sum_{n=0}^{N-1} x(n)\, W_N^{nk}} \qquad k = 0, 1, \ldots, N-1$$

$$\boxed{x(n) = \frac{1}{N}\sum_{k=0}^{N-1} X(k)\, W_N^{-nk}} \qquad n = 0, 1, \ldots, N-1$$

where $W_N = e^{-j2\pi/N}$ is the **twiddle factor**.

The DFT can be written in matrix form:

$$\mathbf{X} = \mathbf{W}_N \mathbf{x}$$

where the matrix entries are:

$$[\mathbf{W}_N]_{kn} = W_N^{kn}, \qquad k,n = 0, 1, \ldots, N-1$$

Thus $\mathbf{W}_N$ is the $N\times N$ DFT matrix. The inverse uses:

$$\mathbf{W}_N^{-1} = \frac{1}{N}\mathbf{W}_N^{\ast}$$

### 2.3.2 Relationship Between DFT and DFS (Discrete Fourier Series)

The DFT and the DFS are closely related but apply to different objects: the DFT operates on a *finite-length* sequence; the DFS operates on an *infinite periodic* sequence. Understanding the bridge between them is essential for correctly interpreting circular convolution, time-domain aliasing, and the DFT convolution theorem.

#### Step 1 — The DFS: transform for periodic sequences

The **Discrete Fourier Series (DFS)** is the frequency-domain representation of a sequence $\tilde{x}(n)$ that is periodic with period $N$, i.e., $\tilde{x}(n + N) = \tilde{x}(n)$ for all $n \in \mathbb{Z}$.

Because $\tilde{x}(n)$ repeats every $N$ samples, it can be decomposed exactly into $N$ complex exponentials with frequencies $\omega_k = 2\pi k/N$:

$$\boxed{\tilde{X}(k) = \sum_{n=0}^{N-1} \tilde{x}(n)\, W_N^{nk}} \qquad \text{(DFS analysis, } k \in \mathbb{Z}\text{)}$$

$$\boxed{\tilde{x}(n) = \frac{1}{N}\sum_{k=0}^{N-1} \tilde{X}(k)\, W_N^{-nk}} \qquad \text{(DFS synthesis, } n \in \mathbb{Z}\text{)}$$

Two important structural facts:

1. **Both sides are periodic with period $N$.** The time-domain sequence $\tilde{x}(n)$ is periodic by assumption. The frequency-domain coefficients $\tilde{X}(k)$ are also periodic: $\tilde{X}(k+N) = \tilde{X}(k)$. This can be verified directly — replacing $k$ by $k+N$ in the analysis formula gives $W_N^{n(k+N)} = W_N^{nk} \cdot W_N^{nN} = W_N^{nk} \cdot 1 = W_N^{nk}$, so the sum is unchanged. The DFS thus describes a *doubly periodic* object: infinite in both time and frequency, with period $N$ in both domains.

2. **The DFS sum only needs one period.** Even though $\tilde{x}(n)$ extends over all integers, the analysis sum only runs over one period $n = 0, \ldots, N-1$ (any consecutive $N$ samples give the same result). This is the key fact exploited in Step 3 below.

#### Step 2 — Periodic extension of a finite-length sequence

Given a finite-length sequence $x(n)$ supported on $0 \leq n \leq N-1$, define its **periodic extension** with period $N$:

$$\tilde{x}(n) \triangleq x(\langle n \rangle_N), \qquad \langle n \rangle_N \triangleq n \bmod N$$

The operator $\langle \cdot \rangle_N$ wraps any integer $n$ into the range $[0, N-1]$ by taking the remainder after dividing by $N$. In other words, $\tilde{x}(n)$ tiles the finite block $x(0), x(1), \ldots, x(N-1)$ infinitely in both directions:

$$\ldots,\; \underbrace{x(0),\, x(1),\, \ldots,\, x(N-1)}_{\text{original block}},\; \underbrace{x(0),\, x(1),\, \ldots,\, x(N-1)}_{\text{copy}},\; \ldots$$

On the canonical interval $0 \leq n \leq N-1$, the two sequences agree exactly: $\tilde{x}(n) = x(n)$.

#### Step 3 — DFT equals one period of the DFS

Now compute the DFS coefficients of $\tilde{x}(n)$:

$$\tilde{X}(k) = \sum_{n=0}^{N-1} \tilde{x}(n)\, W_N^{nk}$$

On the summation interval $0 \leq n \leq N-1$, we have $\tilde{x}(n) = x(n)$ (from Step 2). Substituting:

$$\tilde{X}(k) = \sum_{n=0}^{N-1} x(n)\, W_N^{nk} = X(k)$$

The right-hand side is exactly the DFT definition from §2.3.1. Therefore:

$$\boxed{\tilde{X}(k) = X(k), \quad k = 0, 1, \ldots, N-1}$$

The DFT values $X(k)$ are simply *one period of the (doubly-periodic) DFS coefficients* $\tilde{X}(k)$. The DFT isolates and works with just this one representative period, while the DFS describes the full periodic structure in both domains.

#### Summary: DFT vs. DFS at a glance

| | **DFS** | **DFT** |
|---|---|---|
| Input | Infinite periodic sequence $\tilde{x}(n)$, period $N$ | Finite-length sequence $x(n)$, $0 \leq n \leq N-1$ |
| Output | Infinite periodic coefficients $\tilde{X}(k)$, period $N$ | $N$ complex numbers $X(k)$, $k = 0, \ldots, N-1$ |
| Relationship | Both domains periodic; extends over all $n, k \in \mathbb{Z}$ | One period of the DFS: $X(k) = \tilde{X}(k)$ for $k = 0,\ldots, N-1$ |
| Role | Theoretical framework; explains circular convolution | Practical numerical tool; computed by the FFT |

**Key implication**: Since the DFT is just one period of the DFS, and the DFS diagonalizes *periodic* (circular) convolution, the DFT likewise diagonalizes circular convolution — giving the convolution theorem $x(n) \circledast y(n) \overset{\text{DFT}}{\longleftrightarrow} X(k) \cdot Y(k)$. To compute *linear* convolution of sequences of lengths $L_1$ and $L_2$ via the DFT, the transform length must satisfy $N \geq L_1 + L_2 - 1$ (with zero-padding); otherwise the periodic wrap-around causes the tails of the linear convolution to fold back onto the result — a phenomenon called **time-domain aliasing**.

#### When Does Time-Domain Aliasing Occur?

**Root cause: the DFT implicitly treats every signal as periodic.**

When you take the $N$-point DFT of two sequences, multiply in the frequency domain, and apply the IDFT, the result is an $N$-point **circular** convolution — not a linear convolution. Behind the scenes the DFT periodically extends both $x(n)$ and $h(n)$ with period $N$, convolves in that periodic world, and returns one period of the output.

To see why, we first define the two types of convolution precisely and show how each is computed.

---

**Definition 1 — Linear convolution** $y_{\text{lin}}(n)$

Given a finite-length input $x(n)$ of length $L_1$ (nonzero for $0 \leq n \leq L_1-1$) and a finite-length filter $h(n)$ of length $L_2$ (nonzero for $0 \leq n \leq L_2-1$), their **linear (aperiodic) convolution** is the standard convolution sum over all integers:

$$y_{\text{lin}}(n) = (x \ast h)(n) = \sum_{k=-\infty}^{\infty} x(k)\, h(n-k) = \sum_{k=0}^{L_1-1} x(k)\, h(n-k)$$

The second equality holds because $x(k) = 0$ outside $[0, L_1-1]$. The output $y_{\text{lin}}(n)$ is nonzero only for $0 \leq n \leq L_1 + L_2 - 2$, so its length is exactly $L_1 + L_2 - 1$. No periodicity is assumed; the sequences live on the entire integer line $\mathbb{Z}$.

**How to compute** $y_{\text{lin}}(n)$: slide $h(n)$ past $x(n)$ one sample at a time, multiply element-wise, and sum — the standard "flip-and-drag" operation. For sequences of length $L_1$ and $L_2$, this requires $L_1 \cdot L_2$ multiplications by direct computation, or $O(N \log N)$ multiplications via the DFT (with sufficient zero-padding, as discussed below).

---

**Definition 2 — Circular (periodic) convolution** $y_{\text{circ}}(n)$

Given two finite-length sequences $x(n)$ and $h(n)$, both viewed modulo $N$ (i.e., periodically extended with period $N$), the **$N$-point circular convolution** is:

$$y_{\text{circ}}(n) = \bigl(x \circledast_N h\bigr)(n) = \sum_{k=0}^{N-1} x(k)\, h\!\left(\langle n - k \rangle_N\right), \qquad n = 0, 1, \ldots, N-1$$

where $\langle m \rangle_N = m \bmod N$ denotes the **modulo-$N$** reduction, i.e., $h$ is treated as periodic with period $N$ so that $h(-1)$ wraps to $h(N-1)$, $h(-2)$ wraps to $h(N-2)$, and so on. The result $y_{\text{circ}}(n)$ has exactly $N$ samples.

Equivalently, using the periodic extension $\tilde{h}(n) = h(\langle n \rangle_N)$:

$$y_{\text{circ}}(n) = \sum_{k=0}^{N-1} x(k)\, \tilde{h}(n - k)$$

**How to compute** $y_{\text{circ}}(n)$: the same flip-and-sum as linear convolution, but the shift of $h$ wraps around modulo $N$ instead of extending to $\pm\infty$. In practice, one never computes circular convolution directly in the time domain — the point is to use the DFT: compute $X(k) = \mathrm{DFT}\lbrace x\rbrace$, $H(k) = \mathrm{DFT}\lbrace h\rbrace$, form $Y(k) = X(k) \cdot H(k)$ (pointwise), and recover $y_{\text{circ}}(n) = \mathrm{IDFT}\lbrace Y\rbrace$. This is the DFT convolution theorem, and it works because the $N$-point DFT diagonalizes exactly the $N$-point circular convolution.

---

**Relationship between the two convolutions**

The precise connection is:

$$\boxed{y_{\text{circ}}(n) = \sum_{r=-\infty}^{\infty} y_{\text{lin}}(n - rN), \qquad n = 0, 1, \ldots, N-1}$$

That is, the circular convolution equals the linear convolution **aliased (summed) with period $N$**. If the linear convolution fits inside $N$ samples — i.e., $L_1 + L_2 - 1 \leq N$ — adjacent periodic copies do not overlap and the two are identical. The moment $N < L_1 + L_2 - 1$, the copies overlap and corrupt each other. This is **time-domain aliasing**: the direct dual of frequency-domain aliasing caused by undersampling, now arising from insufficient DFT length.

**Condition for aliasing to occur:**

$$\boxed{N < L_1 + L_2 - 1}$$

**Correct procedure:** zero-pad both sequences to length $N \geq L_1 + L_2 - 1$, compute DFT $\to$ pointwise multiply $\to$ IDFT, and keep the first $L_1 + L_2 - 1$ output samples.

---

#### Numerical Example: What Goes Wrong When $N$ Is Too Small?

Let:

$$x(n) = [1,\; 2,\; 3], \quad\quad L_1 = 3$$

$$h(n) = [1,\; 1], \quad\quad L_2 = 2$$

The required minimum DFT length is $L_1 + L_2 - 1 = 4$.

**Step 1 — Reference: true linear convolution**

$$y_{\text{lin}} = x \ast h = [1,\; 3,\; 5,\; 3] \qquad \text{(length 4)}$$

Point-by-point:

| $n$ | $y_{\text{lin}}(n) = \sum_k x(k)\,h(n-k)$ |
|-----|---------------------------------------------|
| 0 | $x(0)h(0) = 1$ |
| 1 | $x(0)h(1)+x(1)h(0) = 1+2 = 3$ |
| 2 | $x(1)h(1)+x(2)h(0) = 2+3 = 5$ |
| 3 | $x(2)h(1) = 3$ |

---

**Step 2 — $N = 3$ DFT (too short — aliasing expected)**

$N = 3 < 4$, so the condition is violated. Zero-pad $h$ to length 3: $h \to [1, 1, 0]$. The claim is:

$$x(n) \circledast h(n) \;\overset{\text{DFT}}{\longleftrightarrow}\; X(k) \cdot H(k)$$

We verify this by carrying out the full DFT $\to$ pointwise multiply $\to$ IDFT pipeline numerically and checking that it matches the time-domain circular convolution.

Let $W_3 = e^{-j2\pi/3}$. The numerical values needed are:

$$e^{-j2\pi/3} = -\tfrac{1}{2} - j\tfrac{\sqrt{3}}{2}, \qquad e^{-j4\pi/3} = -\tfrac{1}{2} + j\tfrac{\sqrt{3}}{2}$$

**2a — Compute $X(k)$**

$$X(k) = \sum_{n=0}^{2} x(n)\,e^{-j2\pi kn/3}$$

$$X(0) = 1 + 2 + 3 = 6$$

$$X(1) = 1 + 2\!\left(-\tfrac{1}{2}-j\tfrac{\sqrt3}{2}\right) + 3\!\left(-\tfrac{1}{2}+j\tfrac{\sqrt3}{2}\right) = -\tfrac{3}{2} + j\tfrac{\sqrt3}{2}$$

$$X(2) = 1 + 2\!\left(-\tfrac{1}{2}+j\tfrac{\sqrt3}{2}\right) + 3\!\left(-\tfrac{1}{2}-j\tfrac{\sqrt3}{2}\right) = -\tfrac{3}{2} - j\tfrac{\sqrt3}{2}$$

Note $X(2) = X^\ast(1)$, as expected for a real input sequence.

**2b — Compute $H(k)$**

$$H(0) = 1 + 1 + 0 = 2$$

$$H(1) = 1 + 1\cdot\!\left(-\tfrac{1}{2}-j\tfrac{\sqrt3}{2}\right) + 0 = \tfrac{1}{2} - j\tfrac{\sqrt3}{2}$$

$$H(2) = 1 + 1\cdot\!\left(-\tfrac{1}{2}+j\tfrac{\sqrt3}{2}\right) + 0 = \tfrac{1}{2} + j\tfrac{\sqrt3}{2}$$

**2c — Pointwise multiply $Y(k) = X(k) \cdot H(k)$**

$$Y(0) = 6 \times 2 = 12$$

$$Y(1) = \left(-\tfrac{3}{2}+j\tfrac{\sqrt3}{2}\right)\!\left(\tfrac{1}{2}-j\tfrac{\sqrt3}{2}\right) = -\tfrac{3}{4}+j^2\!\left(-\tfrac{3}{4}\right) + j\!\left(\tfrac{3\sqrt3}{4}+\tfrac{\sqrt3}{4}\right) = j\sqrt{3}$$

$$Y(2) = \left(-\tfrac{3}{2}-j\tfrac{\sqrt3}{2}\right)\!\left(\tfrac{1}{2}+j\tfrac{\sqrt3}{2}\right) = -j\sqrt{3}$$

($Y(2) = Y^\ast(1)$, consistent with a real output sequence.)

**2d — IDFT: $y(n) = \tfrac{1}{3}\sum_{k=0}^{2} Y(k)\,e^{j2\pi kn/3}$**

$$y(0) = \frac{1}{3}\!\left[12 + j\sqrt3 + (-j\sqrt3)\right] = \frac{12}{3} = \mathbf{4}$$

For $y(1)$, using $e^{j2\pi/3} = -\frac{1}{2}+j\frac{\sqrt3}{2}$ and $e^{j4\pi/3} = -\frac{1}{2}-j\frac{\sqrt3}{2}$:

$$Y(1)\cdot e^{j2\pi/3} = j\sqrt3\cdot\!\left(-\tfrac{1}{2}+j\tfrac{\sqrt3}{2}\right) = -\tfrac{3}{2}-j\tfrac{\sqrt3}{2}$$

$$Y(2)\cdot e^{j4\pi/3} = -j\sqrt3\cdot\!\left(-\tfrac{1}{2}-j\tfrac{\sqrt3}{2}\right) = -\tfrac{3}{2}+j\tfrac{\sqrt3}{2}$$

$$y(1) = \frac{1}{3}\!\left[12 + \left(-\tfrac{3}{2}-j\tfrac{\sqrt3}{2}\right) + \left(-\tfrac{3}{2}+j\tfrac{\sqrt3}{2}\right)\right] = \frac{9}{3} = \mathbf{3}$$

For $y(2)$, using $e^{j4\pi/3}$ and $e^{j8\pi/3} = e^{j2\pi/3}$ (periodicity):

$$Y(1)\cdot e^{j4\pi/3} = j\sqrt3\cdot\!\left(-\tfrac{1}{2}-j\tfrac{\sqrt3}{2}\right) = \tfrac{3}{2}-j\tfrac{\sqrt3}{2}$$

$$Y(2)\cdot e^{j8\pi/3} = -j\sqrt3\cdot\!\left(-\tfrac{1}{2}+j\tfrac{\sqrt3}{2}\right) = \tfrac{3}{2}+j\tfrac{\sqrt3}{2}$$

$$y(2) = \frac{1}{3}\!\left[12 + \tfrac{3}{2} - j\tfrac{\sqrt3}{2} + \tfrac{3}{2} + j\tfrac{\sqrt3}{2}\right] = \frac{15}{3} = \mathbf{5}$$

The full pipeline gives:

$$y_{\text{circ},\,N=3} = [4,\; 3,\; 5]$$

This numerically confirms $X(k)\cdot H(k) \xrightarrow{\text{IDFT}} x(n)\circledast h(n)$.

Comparing with the linear convolution:

| $n$ | $y_{\text{lin}}(n)$ | $y_{\text{circ},\,N=3}(n)$ | Correct? |
|-----|---------------------|----------------------------|----------|
| 0 | 1 | **4** | ✗ |
| 1 | 3 | 3 | ✓ (coincidence) |
| 2 | 5 | 5 | ✓ |
| 3 | 3 | (absent — folded away) | ✗ |

**Why is $y_{\text{circ}}(0) = 4$ instead of 1?**

The $N=3$ circular convolution equals the linear convolution aliased with period 3:
$$y_{\text{circ}}(n) = y_{\text{lin}}(n) + y_{\text{lin}}(n - 3)$$

At $n = 0$: $\;y_{\text{lin}}(0) + y_{\text{lin}}(0-3) = 1 + y_{\text{lin}}(3) = 1 + 3 = 4$.

The value that should appear at $n = 3$ **wraps around** and adds onto $n = 0$. That is time-domain aliasing. The DFT pipeline produces this automatically because it treats both sequences as period-3, so the modulo-$N$ wrap-around is built into the IDFT basis functions $e^{j2\pi kn/3}$ — no manual folding required.

---

**Step 3 — $N = 4$ DFT (exactly sufficient — no aliasing)**

$N = 4 \geq L_1 + L_2 - 1 = 4$, so the no-aliasing condition is exactly met. Zero-pad both sequences to length 4:

$$x \;\to\; [1,\;2,\;3,\;0], \qquad h \;\to\; [1,\;1,\;0,\;0]$$

The 4-point twiddle factor is $W_4 = e^{-j2\pi/4} = e^{-j\pi/2} = -j$, giving the convenient integer powers:

$$W_4^0 = 1,\quad W_4^1 = -j,\quad W_4^2 = -1,\quad W_4^3 = j$$

**3a — Compute $X(k) = \sum_{n=0}^{3} x(n)\,W_4^{nk}$**

$$X(0) = 1 + 2 + 3 + 0 = 6$$

$$X(1) = 1\cdot 1 + 2\cdot(-j) + 3\cdot(-1) + 0\cdot j = 1 - 2j - 3 = -2 - 2j$$

$$X(2) = 1\cdot 1 + 2\cdot(-1) + 3\cdot 1 + 0\cdot(-1) = 1 - 2 + 3 = 2$$

$$X(3) = 1\cdot 1 + 2\cdot j + 3\cdot(-1) + 0\cdot(-j) = 1 + 2j - 3 = -2 + 2j$$

Note $X(3) = X^\ast(1)$, as expected for a real input sequence.

**3b — Compute $H(k) = \sum_{n=0}^{3} h(n)\,W_4^{nk}$**

$$H(0) = 1 + 1 + 0 + 0 = 2$$

$$H(1) = 1\cdot 1 + 1\cdot(-j) + 0 + 0 = 1 - j$$

$$H(2) = 1\cdot 1 + 1\cdot(-1) + 0 + 0 = 0$$

$$H(3) = 1\cdot 1 + 1\cdot j + 0 + 0 = 1 + j$$

Again $H(3) = H^\ast(1)$, consistent with a real impulse response.

**3c — Pointwise multiply $Y(k) = X(k)\cdot H(k)$**

$$Y(0) = 6\times 2 = 12$$

$$Y(1) = (-2 - 2j)(1 - j) = -2 + 2j - 2j + 2j^2 = -2 - 2 = -4$$

$$Y(2) = 2\times 0 = 0$$

$$Y(3) = (-2 + 2j)(1 + j) = -2 - 2j + 2j + 2j^2 = -2 - 2 = -4$$

Check: $Y(3) = Y^\ast(1) = (-4)^\ast = -4$ ✓

**3d — IDFT: $y(n) = \dfrac{1}{4}\displaystyle\sum_{k=0}^{3} Y(k)\,W_4^{-nk}$**

The inverse twiddle factors are $W_4^{-1} = j$, giving $W_4^{-nk} = j^{nk}$:

$$y(0) = \tfrac{1}{4}\!\left[12 + (-4) + 0 + (-4)\right] = \tfrac{4}{4} = \mathbf{1}$$

$$y(1) = \tfrac{1}{4}\!\left[12\cdot 1 + (-4)\cdot j + 0\cdot(-1) + (-4)\cdot(-j)\right] = \tfrac{1}{4}\!\left[12 - 4j + 4j\right] = \tfrac{12}{4} = \mathbf{3}$$

$$y(2) = \tfrac{1}{4}\!\left[12\cdot 1 + (-4)\cdot(-1) + 0\cdot 1 + (-4)\cdot(-1)\right] = \tfrac{1}{4}\!\left[12 + 4 + 0 + 4\right] = \tfrac{20}{4} = \mathbf{5}$$

$$y(3) = \tfrac{1}{4}\!\left[12\cdot 1 + (-4)\cdot(-j) + 0\cdot(-1) + (-4)\cdot j\right] = \tfrac{1}{4}\!\left[12 + 4j - 4j\right] = \tfrac{12}{4} = \mathbf{3}$$

The full pipeline gives:

$$y_{\text{circ},\,N=4} = [1,\; 3,\; 5,\; 3]$$

Comparing with the linear convolution:

| $n$ | $y_{\text{lin}}(n)$ | $y_{\text{circ},\,N=4}(n)$ | Correct? |
|-----|---------------------|----------------------------|----------|
| 0 | 1 | **1** | ✓ |
| 1 | 3 | **3** | ✓ |
| 2 | 5 | **5** | ✓ |
| 3 | 3 | **3** | ✓ |

This matches the linear convolution exactly. ✓  Because $N = L_1 + L_2 - 1 = 4$, the zero-padded $x(n)$ and $h(n)$ have no periodic wrap-around overlap: the last sample of the linear convolution ($n=3$) lands precisely in the last slot of the $N=4$ period and does **not** fold onto $n=0$. The imaginary parts cancel perfectly in the IDFT (all $Y(k)$ are real, as $Y(1)=Y(3)=-4$), which is a further confirmation that the result is a valid real sequence.

---

**Summary**

| Scenario | Linear conv. length | DFT length $N$ | Outcome |
|----------|---------------------|----------------|---------|
| $N \geq L_1+L_2-1$ | $L_1+L_2-1$ | Sufficient | Circular conv. $=$ linear conv. ✓ |
| $N < L_1+L_2-1$ | Overflows $N$ | Insufficient | Tail wraps around — **time-domain aliasing** ✗ |

Correct pipeline for DFT-based linear convolution:

$$x(n)\xrightarrow{\text{zero-pad to }N} \xrightarrow{\mathrm{DFT}} X(k) \quad\Big|\quad h(n)\xrightarrow{\text{zero-pad to }N} \xrightarrow{\mathrm{DFT}} H(k) \;\longrightarrow\; Y(k)=X(k)H(k) \xrightarrow{\mathrm{IDFT}} y(n)$$

Retain the first $L_1 + L_2 - 1$ samples of $y(n)$; that is $x(n) \ast h(n)$.

### 2.3.3 Main Properties and Uses of the DFT

| Property | Condition | Result |
|----------|-----------|--------|
| Linearity | — | $\mathrm{DFT}\lbrace a x(n)+b y(n)\rbrace = aX(k)+bY(k)$ |
| Circular shift | $x(\langle n-m\rangle_N)$ | $W_N^{mk} X(k)$ |
| Circular convolution | $x(n) \circledast y(n)$ | $X(k)\cdot Y(k)$ |
| Multiplication | $x(n)\cdot y(n)$ | $\frac{1}{N} X(k) \circledast Y(k)$ |
| Conjugate symmetry | $x(n)$ real | $X(N-k) = X^{\ast}(k)$ |
| Parseval's theorem | — | $\sum_{n=0}^{N-1}\lvert x(n)\rvert^2 = \frac{1}{N}\sum_{k=0}^{N-1}\lvert X(k)\rvert^2$ |

**Primary uses**:
1. **Spectral analysis**: Estimates frequency content of a finite-duration signal
2. **Fast linear convolution**: FIR filtering via FFT (overlap-add, overlap-save methods)
3. **Correlation computation**: Cross-correlation and autocorrelation via FFT
4. **Filter design**: Frequency-sampling method

---

**Part II: Transforms for Discrete-Time Signals**

- <a href="#21-discrete-time-fourier-transform-dtft" style="color: #a0a0a0;">2.1 Discrete-Time Fourier Transform (DTFT)</a>
- <a href="#22-z-transform" style="color: #a0a0a0;">2.2 z-Transform</a>
- <a href="#23-discrete-fourier-transform-dft" style="color: #a0a0a0;">2.3 Discrete Fourier Transform (DFT)</a>
- [2.4 Fast Fourier Transform (FFT)](#24-fast-fourier-transform-fft)

---

## 2.4 Fast Fourier Transform (FFT)

### 2.4.4 Divide-and-Conquer Strategy and Twiddle Factor Properties

Direct DFT computation requires $O(N^2)$ complex multiplications and additions. The FFT exploits two fundamental properties of the twiddle factor $W_N = e^{-j2\pi/N}$:

**Periodicity**:

$$W_N^{r+N} = W_N^r$$

**Symmetry**:

$$W_N^{r+N/2} = -W_N^r, \qquad W_N^{N/2} = -1, \qquad W_{2N}^{2r} = W_N^r$$

Using a divide-and-conquer strategy, an $N$-point DFT ($N = 2^m$) is recursively split into two $N/2$-point DFTs, reducing complexity from $O(N^2)$ to $O(N\log_2 N)$.

### 2.4.5 Radix-2 DIT and DIF FFT

#### Decimation-in-Time (DIT) FFT

Split $x(n)$ into even-indexed and odd-indexed subsequences:

$$x_1(n) = x(2n), \quad x_2(n) = x(2n+1), \quad n = 0, 1, \ldots, N/2-1$$

Then:

$$X(k) = \underbrace{\sum_{n=0}^{N/2-1} x(2n)\, W_{N/2}^{nk}}_{U(k)} + W_N^k \underbrace{\sum_{n=0}^{N/2-1} x(2n+1)\, W_{N/2}^{nk}}_{V(k)}$$

Using the symmetry $W_N^{k+N/2} = -W_N^k$, the **butterfly equations** are:

$$\boxed{X(k) = U(k) + W_N^k V(k)} \qquad k = 0, 1, \ldots, N/2-1$$

$$\boxed{X(k+N/2) = U(k) - W_N^k V(k)}$$

Apply recursively for $m = \log_2 N$ stages.

> ![Figure 2.3](<./CourseADSP2026/Fig/Chapter_1/fig_2_3.jpg>)
>
> *Figure 2.3: 8-point DIT-FFT signal flow graph.*

#### Decimation-in-Frequency (DIF) FFT

Split $x(n)$ into the first half and second half:

$$X(2k) = \sum_{n=0}^{N/2-1}[x(n) + x(n+N/2)]\, W_{N/2}^{nk}$$

$$X(2k+1) = \sum_{n=0}^{N/2-1}[x(n) - x(n+N/2)]\, W_N^n\, W_{N/2}^{nk}$$

**Comparison**:

| | DIT-FFT | DIF-FFT |
|---|---------|---------|
| Input order | Bit-reversed | Natural |
| Output order | Natural | Bit-reversed |
| Structure | Butterfly inputs combined | Butterfly outputs split |
| Complexity | $O(N\log_2 N)$ | $O(N\log_2 N)$ |

### 2.4.1 How Much Faster Is FFT than Direct DFT on a CPU?

The FFT does **not** compute a different transform. It computes the same DFT values, but reorganizes the calculation to reuse intermediate results.

For an $N$-point transform, the direct DFT evaluates

$$
X(k)=\sum_{n=0}^{N-1}x(n)e^{-j2\pi kn/N}, \qquad k=0,1,\ldots,N-1.
$$

Each of the $N$ output bins uses all $N$ input samples, so the dominant computational cost grows as

$$
\boxed{O(N^2)}.
$$

A radix-2 FFT recursively splits the DFT into smaller transforms and reduces the dominant cost to

$$
\boxed{O(N\log_2N)}.
$$

Ignoring constant factors, the ratio of the two growth terms is

$$
\frac{N^2}{N\log_2N}=\frac{N}{\log_2N}.
$$

This ratio is useful for understanding asymptotic growth, but it is **not** an exact prediction of runtime. Real timing also depends on function-call overhead, implementation constants, cache behavior, memory traffic, vector instructions, and the quality of the underlying numerical libraries.

#### CPU experiment: matrix DFT versus NumPy FFT

The linked Colab notebook compares:

1. a direct DFT implemented as multiplication by the full $N\times N$ DFT matrix; and
2. `numpy.fft.fft`, an optimized CPU FFT implementation.

The DFT matrix is constructed **outside** the timed region. Otherwise, the measurement would include the cost of evaluating $N^2$ complex exponentials and allocating the matrix, which would exaggerate the runtime difference.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HJm8PkVRJNkw1eqGHrdmDUhIaXHwp28v?usp=sharing)

One CPU run produced the following results:

**Total system RAM: 12.67 GB**

| $N$ | Theory $N/\log_2(N)$ | Matrix DFT (ms) | FFT (ms) | Measured speedup | Maximum error | DFT memory (MB) | FFT memory (MB) | DFT/RAM | FFT/RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 6.4 | 0.001974 | 0.008433 | 0.2 | $7.30\times10^{-14}$ | 0.017 | 0.001 | 0.0001% | 0.000008% |
| 64 | 10.7 | 0.043887 | 0.014811 | 3.0 | $2.10\times10^{-13}$ | 0.064 | 0.002 | 0.0005% | 0.000015% |
| 128 | 18.3 | 0.008932 | 0.016706 | 0.5 | $1.35\times10^{-12}$ | 0.254 | 0.004 | 0.0020% | 0.000030% |
| 256 | 32.0 | 0.032389 | 0.019282 | 1.7 | $4.11\times10^{-12}$ | 1.008 | 0.008 | 0.0078% | 0.000060% |
| 512 | 56.9 | 0.183227 | 0.025618 | 7.2 | $1.20\times10^{-11}$ | 4.016 | 0.016 | 0.0309% | 0.000120% |
| 1024 | 102.4 | 0.859150 | 0.033769 | 25.4 | $3.53\times10^{-11}$ | 16.031 | 0.031 | 0.1235% | 0.000241% |
| 2048 | 186.2 | 7.523412 | 0.050983 | 147.6 | $1.03\times10^{-10}$ | 64.062 | 0.062 | 0.4937% | 0.000482% |
| 4096 | 341.3 | 30.291469 | 0.081899 | 369.9 | $4.10\times10^{-10}$ | 256.125 | 0.125 | 1.9739% | 0.000963% |
| 8192 | 630.2 | 123.321082 | 0.173684 | 710.0 | $1.32\times10^{-9}$ | 1024.250 | 0.250 | 7.8937% | 0.001927% |

The results illustrate three important points.

**Small transforms are dominated by fixed overhead.** For $N=32$ and $N=64$, both computations finish extremely quickly. Function calls, loop overhead, timer resolution, and numerical-library setup occupy a substantial fraction of the measured time. Therefore, the practical speedup is much smaller than the asymptotic ratio.

**The complexity difference becomes visible as $N$ grows.** At $N=1024$, the measured speedup is approximately $25.4$; it increases to $147.6$ at $N=2048$ and $710.0$ at $N=8192$. As $N$ grows, the $N^2$ work of the matrix DFT increasingly dominates fixed overhead.

**Measured speedup may exceed the simple theoretical ratio.** At $N=8192$, the full complex DFT matrix contains $8192^2$ elements. With `complex128`, it occupies approximately

$$
8192^2\times16\ \text{bytes}\approx1.07\ \text{GB}.
$$

Reading this matrix stresses the CPU cache and memory hierarchy. The FFT does not store a full $N\times N$ transform matrix; it performs staged butterfly operations using only $O(N)$ working storage. Consequently, the FFT benefits not only from fewer arithmetic operations, but also from much lower memory traffic.

The nonzero maximum error is expected. Direct DFT and FFT perform the same mathematical transform, but they add and multiply floating-point numbers in different orders. The resulting errors of approximately $10^{-14}$ to $10^{-9}$ are ordinary floating-point roundoff and confirm that the two outputs agree numerically.

A logarithmic vertical axis makes the runtime difference easier to visualize; the linked Colab notebook generates this plot directly.

> **Conclusion.** FFT acceleration is modest for very small $N$, but becomes dramatic as $N$ grows. The advantage comes from both the reduction from $O(N^2)$ to $O(N\log N)$ and the FFT's much better memory behavior.

### 2.4.2 Is FFT Actually Deployed on CPUs in Real Systems?

Yes. CPUs are probably the **most widespread general-purpose platform** for FFT software, although they are not always the platform with the highest throughput or lowest power.

CPU FFTs are common in:

- MATLAB, NumPy, SciPy, and engineering simulation programs;
- audio spectrum analysis and acoustic measurement;
- vibration monitoring and condition diagnosis;
- image and video processing;
- laboratory instruments and desktop signal-analysis software;
- moderate-size filtering, correlation, and convolution;
- control and monitoring systems where FFT is only one small step in a larger software pipeline.

Typical optimized CPU libraries include FFTW, Intel oneMKL, Apple Accelerate, and the FFT backends used by NumPy and SciPy. They exploit vector instructions, multithreading, cache blocking, and specialized kernels for different transform lengths.

The main reason to keep an FFT on the CPU is often **data locality**, not peak arithmetic performance. If the input data already resides in CPU memory and the next processing stage also runs on the CPU, transferring the data to another accelerator may cost more than the FFT itself.

However, production systems use several different platforms depending on where the FFT sits in the system:

| Deployment context | Common platform | Main reason |
|---|---|---|
| Desktop software, scientific scripts, moderate workloads | CPU | Simplicity, mature libraries, data already in host memory |
| Large offline reconstruction and scientific computing | CPU + GPU or GPU | High throughput for large or batched transforms |
| Real-time sonar and hydrophone-array front ends | FPGA, DSP, or ASIC | Continuous streaming, deterministic latency, low power |
| Battery-powered embedded sensors (e.g. sonobuoys, autonomous underwater vehicles) | DSP or dedicated ASIC block | Very high energy efficiency on limited power |
| Research prototypes and flexible real-time systems | FPGA + CPU/GPU | FPGA handles the streaming front end; CPU/GPU handles flexible back-end processing |

A typical real-time sensing chain is

1. **ADC**
2. **FPGA / DSP / ASIC**
   - digital down-conversion
   - filtering and decimation
   - FFT or pulse compression
   - preliminary beamforming
3. **CPU / GPU**
   - visualization
   - tracking
   - detection and recognition
   - neural-network inference

Therefore, the most accurate practical summary is:

- **CPU:** broadest software use;
- **GPU:** strongest for large offline or batched FFT throughput;
- **FPGA/DSP/ASIC:** common in continuous real-time signal chains;

The hardware choice is determined less by the abstract FFT algorithm than by four system questions:

1. Where is the data produced?
2. Where is the next processing stage executed?
3. What latency and throughput are required?
4. What are the power and programmability constraints?

### 2.4.3 When Can a GPU Greatly Accelerate FFT?

A GPU can accelerate both a **single large FFT** and **many repeated FFTs**. Nevertheless, its strongest and most reliable advantage usually appears when there is enough independent work to occupy many GPU execution units.

#### Case 1: many independent transforms

Suppose a sonar dataset has dimensions

$$
\text{ping}\times\text{channel}\times\text{fast-time sample}.
$$

For example,

$$
10{,}000\times128\times4096.
$$

If a 4096-point FFT is applied along the last dimension, the workload contains

$$
10{,}000\times128=1{,}280{,}000
$$

independent FFTs. This is an ideal GPU workload because many transforms can be scheduled concurrently.

The same pattern occurs in:

- multi-channel sonar range processing;
- Doppler processing over many range bins;
- MRI and ultrasound reconstruction over many slices or coils;
- image or video frequency-domain processing;
- spectral methods in computational fluid dynamics;
- frequency-domain convolution for large batches of signals.

GPU libraries refer to this arrangement as a **batched FFT**.

#### Case 2: one sufficiently large transform

One large FFT is also parallel. Within each FFT stage, many butterfly operations are independent and can execute simultaneously. Modern GPU FFT libraries can therefore outperform CPUs on large one-dimensional, two-dimensional, and three-dimensional transforms.

However, a single large FFT is often limited by:

- global-memory bandwidth;
- repeated reading and writing between FFT stages;
- stage-to-stage synchronization;
- non-contiguous or strided access patterns;
- cache capacity;
- GPU launch and data-transfer overhead.

Thus, one large FFT can benefit from a GPU, but it does not always achieve the same efficiency as a large batch of medium-size transforms.

#### Case 3: the data already resides on the GPU

GPU acceleration is most useful when the FFT is part of a longer GPU pipeline, for example:

<p class="flow-chain">GPU-resident input<span class="chain-arrow">→</span>FFT<span class="chain-arrow">→</span>frequency-domain multiplication<span class="chain-arrow">→</span>inverse FFT<span class="chain-arrow">→</span>neural network or image reconstruction</p>

If the program instead performs

<p class="flow-chain">CPU memory<span class="chain-arrow">→</span>copy to GPU<span class="chain-arrow">→</span>one small FFT<span class="chain-arrow">→</span>copy back to CPU</p>

PCIe transfer and kernel-launch overhead may dominate the actual FFT computation. A small CPU FFT may then be faster end to end.

#### Why GPU FFT is not identical to neural-network acceleration

Both FFTs and neural networks involve parallel computation, synchronization, and memory access. The important distinction is **arithmetic intensity**: the amount of arithmetic performed per byte moved from memory.

A butterfly performs only a small number of complex additions and multiplications after reading and before writing its data. FFT is therefore often relatively memory-bound.

By contrast, a large matrix multiplication

$$
C=AB
$$

reuses blocks of $A$ and $B$ many times while producing many multiply-accumulate operations. Its arithmetic intensity can be much higher, and GPU Tensor Cores are explicitly optimized for this pattern. This is why neural-network layers can use GPU compute resources more efficiently than some FFT workloads, even though both are highly parallel.

#### GPU, FPGA, and DSP are all parallel

It is incorrect to describe a GPU as one high-frequency execution path and an FPGA as the only parallel device. GPUs contain many parallel execution units and deeply pipelined arithmetic units. The difference is that:

- a **GPU** provides a fixed, programmable, massively parallel architecture;
- an **FPGA** allows the designer to construct a custom spatial pipeline and choose the exact parallelism, buffering, and numerical precision;
- a **DSP** provides programmable signal-processing cores with specialized multiply-accumulate and addressing instructions;
- an **ASIC** fixes a custom design permanently for maximum efficiency at production scale.

For a fixed streaming chain such as DDC<span class="chain-arrow">→</span>FIR<span class="chain-arrow">→</span>FFT<span class="chain-arrow">→</span>beamforming, an FPGA or ASIC can connect dedicated stages directly with on-chip FIFOs, use carefully selected fixed-point widths, and avoid repeated trips through general-purpose memory. This can give much lower and more predictable latency and power.

For a flexible offline pipeline with many frames, channels, or experiments, the GPU is often more practical because it combines high throughput with mature software libraries and easy reprogramming.

#### Practical decision guide

| Situation | Usually preferred |
|---|---|
| One small FFT with data in CPU memory | CPU |
| Many medium-size independent FFTs | GPU |
| One very large 1D/2D/3D FFT | GPU or multicore CPU; benchmark both |
| FFT embedded in a larger GPU reconstruction or AI pipeline | GPU |
| Continuous real-time FFT directly after ADC | FPGA, DSP, or ASIC |
| Fixed low-power embedded sensing product (e.g. a sonobuoy) | DSP or ASIC |
| Rapidly changing research algorithm | CPU or GPU |

> **Key conclusion.** A GPU provides the largest FFT acceleration when the workload is large enough to amortize launch and transfer overhead, exposes substantial parallelism, and keeps the data on the GPU for subsequent processing. Large batches of independent transforms are the clearest example.

### 2.4.6 Computational Complexity

For $N = 2^m$:

| Algorithm | Complex Multiplications | Complex Additions |
|-----------|------------------------|------------------|
| Direct DFT | $N^2$ | $N(N-1)$ |
| Radix-2 FFT | $\dfrac{N}{2}\log_2 N$ | $N\log_2 N$ |
| Speedup | $\dfrac{2N}{\log_2 N}$ | $\approx \dfrac{N}{\log_2 N}$ |

**Example** ($N = 1024 = 2^{10}$): Direct DFT requires $1{,}048{,}576$ multiplications; the FFT requires only $5{,}120$ — a speedup of $\approx 200\times$.

### 2.4.7 Bit-Reversal Permutation

> **Why DIT requires bit-reversed input.** Recall that DIT (Decimation-in-Time, §2.4.5) splits the input **recursively by even/odd indices** at each stage:
> - Stage 1: separate by bit 0 (even/odd) → two groups of $N/2$
> - Stage 2: within each group, separate by bit 1 → four groups of $N/4$
> - $\vdots$
> - Stage $m$: separate by bit $m-1$ → $N$ individual samples
>
> Because each stage sorts by one bit, starting from the **rightmost bit** (bit 0, which determines even/odd) and moving leftward to bit $m-1$, after all $m$ stages the element originally at index $n$ ends up at the position whose binary representation is $n$'s bits **written in reverse order**. This bit-reversed ordering is therefore not an arbitrary pre-processing step — it is the **natural outcome of DIT's recursive even/odd decomposition**, baked into the algorithm itself.
>
> By contrast, **DIF** (Decimation-in-Frequency, §2.4.5) splits the *output* spectrum first (even/odd frequency bins), so the *output* ends up in bit-reversed order while the input remains in natural order — a perfect input/output duality between DIT and DIF.

In **DIT-FFT** (Decimation-in-Time FFT), the input sequence must therefore be reordered into **bit-reversed** order before the butterfly stages can proceed. The bit-reversed index is obtained by reversing the $m$-bit binary representation of $n$:

| Index $n$ | Binary ($m=3$) | Bit-reversed | Reordered index |
|-----------|---------------|-------------|-----------------|
| 0 | 000 | 000 | 0 |
| 1 | 001 | 100 | 4 |
| 2 | 010 | 010 | 2 |
| 3 | 011 | 110 | 6 |
| 4 | 100 | 001 | 1 |
| 5 | 101 | 101 | 5 |
| 6 | 110 | 011 | 3 |
| 7 | 111 | 111 | 7 |

Here $\operatorname{br}(n)$ denotes the **bit-reversed index** of $n$. If the $m$-bit binary representation of $n$ is

$$
n = (b_{m-1}\cdots b_1 b_0)_2,
$$

then

$$
\operatorname{br}(n) = (b_0 b_1 \cdots b_{m-1})_2,
$$

which is obtained by mirroring those bits.

For example, when $m=3$:

$$
\operatorname{br}(1) = \operatorname{br}(001_2) = 100_2 = 4,
$$

and

$$
\operatorname{br}(3) = \operatorname{br}(011_2) = 110_2 = 6,
$$

consistent with the table above.

The permutation can be performed in-place with an $O(N)$ algorithm: compare each index with its bit-reverse and swap if $n \lt \text{br}(n)$. The condition $n < \text{br}(n)$ ensures each pair is swapped exactly once; indices satisfying $\text{br}(n) = n$ (such as $0$ and $7$ in the $N=8$ example) are already in their correct positions and require no action.

**FFT variants**:
- **Radix-4 FFT**: Groups of 4; further reduces multiplicative count
- **Split-radix FFT**: Best known operation count for power-of-2 $N$
- **Mixed-radix FFT**: Handles arbitrary $N$ by factoring $N = N_1 \times N_2 \times \cdots$ (used in FFTW)

---

### Answer to the Guiding Question

**Question.** A passive hydrophone sampled at $f_s=8\,\text{kHz}$ captures eight noise-free samples of a propeller tone, $x(n)=2\cos(\pi n/2)$ for $0\le n\le7$. Which two 8-point DFT bins contain the tone, what are their complex DFT values, and what physical frequencies do they represent? If an onboard processor computes the spectrum with a radix-2 FFT, how many complex multiplications are required instead of direct DFT evaluation, and what is the numerical reduction factor?

**Answer.**

The DFT basis frequency is $2\pi k/N$. Since

$$\frac{\pi}{2}=\frac{2\pi(2)}{8},$$

the positive-frequency component lies in bin $k=2$ and its conjugate negative-frequency component lies in bin $k=8-2=6$. Writing the cosine as two exponentials,

$$x(n)=e^{j\pi n/2}+e^{-j\pi n/2},$$

shows that each aligned exponential contributes $N=8$ to its bin. Therefore

$$X(2)=8+j0,\qquad X(6)=8+j0,$$

and all other DFT coefficients are zero. The bin spacing is $f_s/N=1000\,\text{Hz}$, so $k=2$ represents $+2000\,\text{Hz}$ and $k=6$ represents $6000\,\text{Hz}$ on $[0,f_s)$, equivalently $-2000\,\text{Hz}$.

A direct 8-point DFT needs $N^2=64$ complex multiplications under the standard count used here. A radix-2 FFT needs

$$\frac{N}{2}\log_2N=\frac82\cdot3=12.$$

The reduction factor is $64/12=5.333$. **Numerically, the only nonzero bins are $k=2$ and $k=6$, both equal to $8$, representing $\pm2\,\text{kHz}$; the FFT uses $12$ rather than $64$ complex multiplications, a $5.33\times$ reduction.**

---

# Part III: Digital Filter Structures and Design

---

### Guiding Question

A four-tap FIR smoother is proposed for an underwater acoustic pressure sensor:

$$H(z)=\frac14\left(1+z^{-1}+z^{-2}+z^{-3}\right).$$

Determine its tap values, number of delay elements in a direct-form realization, DC gain, gains at $\omega=\pi/2$ and $\omega=\pi$, and group delay. For a sensor input $x(n)=4+2(-1)^n$ consisting of a constant pressure offset plus sample-to-sample electronic ripple, what steady-state output remains?

The transform tools of Part II reveal what a given system does, but selecting a realizable structure and reading its filtering behavior from its coefficients requires Part III.

---

> 📖 Textbook §2.3 (Discrete-Time Systems); §2.4 (Minimum-Phase and System Invertibility); §2.5 (Lattice Filter Realizations)

---

**Part III: Digital Filter Structures and Design**

- [3.0 Characterizing Discrete-Time Systems](#30-characterizing-discrete-time-systems)
- <a href="#31-fir-filter-implementations" style="color: #a0a0a0;">3.1 FIR Filter Implementations</a>
- <a href="#32-iir-filter-implementations" style="color: #a0a0a0;">3.2 IIR Filter Implementations</a>
- <a href="#33-digital-filter-design" style="color: #a0a0a0;">3.3 Digital Filter Design</a>

---

## 3.0 Characterizing Discrete-Time Systems

> **Guiding question**: How do we characterize a discrete-time system and design it to perform a desired signal transformation?

A **discrete-time LTI (Linear Time-Invariant) system** is any processor that maps an input sequence $x(n)$ to an output sequence $y(n)$ while satisfying two properties:
- **Linearity**: $\mathcal{H}\lbrace ax_1(n) + bx_2(n)\rbrace = a\mathcal{H}\lbrace x_1(n)\rbrace + b\mathcal{H}\lbrace x_2(n)\rbrace$
- **Time-invariance**: if $y(n) = \mathcal{H}\lbrace x(n)\rbrace$, then $\mathcal{H}\lbrace x(n-k)\rbrace = y(n-k)$ for any integer $k$

These two properties together guarantee that an LTI system is *completely characterized* by a single function — its **impulse response** $h(n)$ — and that system behavior in frequency is described by the **frequency response** $H(e^{j\omega})$. The difference equation is the computational recipe for implementing the system.

---

### 3.0.1 The Difference Equation — Computational Recipe for a Filter

The most general form of a causal LTI digital filter is the **$N$-th order Linear Constant-Coefficient Difference Equation (LCCDE)**:

$$\boxed{y(n) = \underbrace{-\sum_{k=1}^{N} b_k\, y(n-k)}_{\text{feedback (IIR part)}} + \underbrace{\sum_{k=0}^{M} a_k\, x(n-k)}_{\text{feedforward (FIR part)}}}$$

or in the equivalent symmetric form (dividing through and setting $b_0 = 1$):

$$\sum_{k=0}^{N} b_k\, y(n-k) = \sum_{k=0}^{M} a_k\, x(n-k)$$

**What each term means physically**: At each time step $n$, the new output $y(n)$ is formed by two contributions: (i) a weighted sum of the current and past $M$ *inputs* $x(n), x(n-1), \ldots, x(n-M)$ — the **feedforward path**, which "looks backward" through the input — and (ii) a weighted sum of the past $N$ *outputs* $y(n-1), \ldots, y(n-N)$ — the **feedback path**, which feeds the system's own past decisions back into the computation.

> **Why does feedback matter so much?** Feedback is what makes a filter's impulse response potentially infinite. A single tap of feedback — even just $y(n) = a\,y(n-1) + x(n)$ — means the output at time $n$ depends on $y(n-1)$, which depended on $y(n-2)$, and so on: the influence of a single input impulse propagates indefinitely into the future. Remove all feedback (set all $b_k = 0$, $k \geq 1$), and the equation collapses to a pure weighted sum of inputs — the impulse response is finite by construction.

**The FIR/IIR split directly from the difference equation:**

| Condition | Filter type | Equation reduces to |
|---|---|---|
| All $b_k = 0$ for $k \geq 1$ | **FIR** | $y(n) = \sum_{k=0}^{M} a_k\, x(n-k)$ — pure feedforward |
| At least one $b_k \neq 0$ | **IIR** | Full **Linear Constant-Coefficient Difference Equation (LCCDE)** with feedback: $y(n) = -\sum_{k=1}^{N} b_k\,y(n-k) + \sum_{k=0}^{M} a_k\,x(n-k)$ |

The z-transform of the LCCDE (assuming zero initial conditions) gives the **transfer function** directly. Taking $\mathcal{Z}\lbrace\cdot\rbrace$ of both sides and using the shift property $\mathcal{Z}\lbrace x(n-k)\rbrace = z^{-k} X(z)$:

$$\left(\sum_{k=0}^{N} b_k\, z^{-k}\right) Y(z) = \left(\sum_{k=0}^{M} a_k\, z^{-k}\right) X(z)$$

$$\boxed{H(z) = \frac{Y(z)}{X(z)} = \frac{\sum_{k=0}^{M} a_k\, z^{-k}}{\sum_{k=0}^{N} b_k\, z^{-k}} = \frac{A(z)}{B(z)}}$$

**FIR**: denominator $B(z) = 1$ (constant); $H(z)$ is a polynomial — all poles are at the origin $z = 0$.
**IIR**: $B(z)$ is a nontrivial polynomial; $H(z)$ is rational — poles can be anywhere in the $z$-plane.

---

### 3.0.2 The Impulse Response — Complete Characterization of an LTI System

**Definition**: The **impulse response** $h(n)$ is the output of the system when the input is a unit impulse:

$$h(n) = \mathcal{H}\lbrace\delta(n)\rbrace \quad \text{(with zero initial conditions)}$$

**Why $h(n)$ completely determines the system**: Any input signal can be decomposed into a weighted sum of shifted impulses (the sifting property):

$$x(n) = \sum_{k=-\infty}^{\infty} x(k)\, \delta(n-k)$$

By linearity, the system responds to each $x(k)\,\delta(n-k)$ with $x(k)\,h(n-k)$ (scaled + shifted impulse response). By time-invariance, those shifted responses are exact copies. Summing over all $k$:

$$\boxed{y(n) = x(n) \ast h(n) = \sum_{k=-\infty}^{\infty} x(k)\, h(n-k)}$$

This is the **convolution sum** — the universal input-output relationship for any LTI system, regardless of structure. Knowing $h(n)$ means knowing the system's response to *every* possible input.

> **Intuitive picture**: $h(n)$ is the system's "memory trace" — the record of how long and how strongly the system rings after being struck by a single unit impulse. A short, decaying $h(n)$ means the system forgets its input quickly. A long $h(n)$ means the system "remembers" the input for many samples — either because the designer deliberately chose many taps (FIR), or because feedback causes the response to decay slowly (IIR).

**Computing $h(n)$ from the difference equation**: Set $x(n) = \delta(n)$ and solve the LCCDE with zero initial conditions. For an FIR filter, **where $M$ is the filter order and $M+1$ is the number of taps**: each tap corresponds to one coefficient $a_k$ ($k = 0, 1, \ldots, M$) multiplying a delayed copy of the input $x(n-k)$. The filter order $M$ determines both the length of the impulse response and the computational cost: every output sample requires exactly $M+1$ multiplications and $M$ additions, one per tap.

$$h(n) = \sum_{k=0}^{M} a_k\, \delta(n-k) = \begin{cases} a_n & 0 \leq n \leq M \\ 0 & \text{otherwise} \end{cases}$$

The impulse response *is* the coefficient sequence. For an IIR filter, the feedback generates an infinite tail. **Canonical example** — first-order recursive filter $y(n) = a\,y(n-1) + x(n)$, $\lvert a\rvert < 1$:

$$h(n) = a^n\, u(n) = \begin{cases} a^n & n \geq 0 \\ 0 & n < 0 \end{cases}$$

Even though the difference equation has only two terms, the impulse response is a geometrically decaying infinite sequence. This single pole at $z = a$ can approximate a sharp lowpass or highpass filter far more efficiently than an FIR would.

> **Deep dive: why one pole, and why can it be both lowpass and highpass?**
>
> **① Why just one pole**
>
> The first-order recursive filter $y(n) = ay(n-1) + x(n)$ has transfer function:
>
> $$H(z) = \frac{1}{1 - az^{-1}} = \frac{z}{z - a}$$
>
> The denominator is linear in $z$, so it has exactly **one root — the pole at $z = a$**. There is also a zero at $z = 0$ (the origin), but a zero at the origin contributes no frequency-selective behavior: its distance from any point $e^{j\omega}$ on the unit circle is always $\lvert e^{j\omega} - 0\rvert = 1$ — a constant. So all the filter's frequency shaping comes from the single pole alone.
>
> **② Geometric interpretation of the frequency response**
>
> Evaluating $H(z)$ on the unit circle ($z = e^{j\omega}$):
>
> $$\lvert H(e^{j\omega})\rvert = \frac{1}{\lvert e^{j\omega} - a\rvert}$$
>
> The denominator $\lvert e^{j\omega} - a\rvert$ is the **Euclidean distance** in the complex plane from the unit-circle point $e^{j\omega}$ to the pole $z = a$. As $\omega$ sweeps from $0$ to $\pi$, this distance changes, and the magnitude response is **large wherever the unit circle passes closest to the pole** and small where it is farthest away.
>
> **③ Lowpass filter: $0 < a < 1$ (pole on the positive real axis)**
>
> The pole sits close to the point $z = +1$ (which corresponds to DC, $\omega = 0$):
>
> | Frequency | Unit-circle point | Distance to pole $a$ | $\lvert H\rvert$ |
> |-----------|-------------------|-----------------------|-------|
> | DC ($\omega = 0$) | $e^{j0} = +1$ | $1 - a$ (small, since $a \approx 1$) | **large** |
> | Nyquist ($\omega = \pi$) | $e^{j\pi} = -1$ | $1 + a$ (large) | **small** |
>
> Low frequencies are amplified, high frequencies are suppressed → **lowpass behavior**. The closer $a$ is to $1$, the smaller the DC-pole distance, the higher and sharper the low-frequency peak.
>
> **④ Highpass filter: $-1 < a < 0$ (pole on the negative real axis)**
>
> The pole now sits close to $z = -1$ (which corresponds to the Nyquist frequency, $\omega = \pi$):
>
> | Frequency | Unit-circle point | Distance to pole $a < 0$ | $\lvert H\rvert$ |
> |-----------|-------------------|---------------------------|-------|
> | DC ($\omega = 0$) | $+1$ | $1 - a = 1 + \lvert a\rvert$ (large) | **small** |
> | Nyquist ($\omega = \pi$) | $-1$ | $\lvert{-1 - a}\rvert = 1 - \lvert a\rvert$ (small, since $a \approx -1$) | **large** |
>
> High frequencies are amplified, low frequencies are suppressed → **highpass behavior**. Symmetrically, as $a \to -1$, the filter sharpens at the Nyquist end.
>
> **⑤ Why more efficient than FIR**
>
> An FIR filter with $M$ taps achieves its frequency selectivity by choosing $M+1$ coefficients — more taps means sharper cutoff, but always at the cost of $M+1$ multiplications per sample. A single-pole IIR requires **exactly 1 multiplication and 1 addition per sample**, regardless of how sharp the desired rolloff is: sharpening is achieved by pushing $\lvert a\rvert$ closer to $1$ — a change to a single number, not an increase in computation. This is the fundamental computational advantage of poles over taps: a pole close to the unit circle creates a tall, narrow peak in $\lvert H(e^{j\omega})\rvert$ essentially for free.

{% include figures/pole-zplane.html %}

> ![Figure 3.0a](<./CourseADSP2026/Fig/Chapter_1/fig_3_0a.png>)
>
> *Figure 3.0a: Impulse responses contrasted. (Left) FIR: $h(n)$ has finite support — the 8-tap example has exactly 8 nonzero values and decays to zero in finite time. (Right) IIR: first-order recursive filter with $a = 0.8$; $h(n) = 0.8^n u(n)$ decays exponentially but is theoretically nonzero for all $n \geq 0$. The practical consequence: the FIR requires 8 multiplications per sample; the IIR achieves a similarly shaped frequency response with 2.*

**BIBO stability from $h(n)$**: The system is bounded-input bounded-output (BIBO) stable if and only if $h(n)$ is absolutely summable:

$$\sum_{n=-\infty}^{\infty} \lvert h(n)\rvert < \infty$$

For rational $H(z)$, this is equivalent to all poles lying strictly inside the unit circle. FIR filters have all poles at the origin and are therefore **unconditionally stable** regardless of coefficient values — no stability check is ever required.

> **Why poles inside the unit circle ↔ absolute summability: the full argument**
>
> **Step 1 — What is a pole?** A *rational* transfer function is one expressible as a ratio of polynomials in $z^{-1}$ (or equivalently $z$):
> $$H(z) = \frac{B(z)}{A(z)} = \frac{b_0 + b_1 z^{-1} + \cdots + b_M z^{-M}}{1 + a_1 z^{-1} + \cdots + a_N z^{-N}}$$
> The **poles** $\lbrace p_1, p_2, \ldots, p_N\rbrace$ are the roots of the denominator polynomial $A(z)$ — the values of $z$ at which $H(z) \to \infty$. They fully determine the system's natural (unforced) behavior: how the system "rings" after an impulse.
>
> **Step 2 — Partial fraction expansion turns $H(z)$ into geometric sequences.** For a causal system with $N$ distinct poles, the partial fraction expansion gives:
> $$H(z) = \sum_{k=1}^{N} \frac{A_k}{1 - p_k z^{-1}} + (\text{FIR terms if } M \geq N)$$
> Taking the inverse z-transform of each term (using the pair $\dfrac{1}{1 - pz^{-1}} \xrightarrow{\mathcal{Z}^{-1}} p^n u(n)$ for a causal system):
> $$h(n) = \left(\sum_{k=1}^{N} A_k\, p_k^n\right) u(n) + (\text{finite-length FIR part})$$
> Each pole $p_k$ contributes a **geometric sequence** $p_k^n$ to the impulse response. The stability question reduces to: when is $\sum_{n=0}^{\infty} \lvert p_k^n\rvert = \sum_{n=0}^{\infty} \lvert p_k\rvert^n$ finite?
>
> **Step 3 — The geometric series test decides stability.** This is a standard geometric series:
> $$\sum_{n=0}^{\infty} \lvert p_k\rvert^n =
> \begin{cases}
> \dfrac{1}{1 - \lvert p_k\rvert} < \infty, & \text{if } \lvert p_k\rvert < 1 \quad \text{(stable)} \\
> \text{diverges}, & \text{if } \lvert p_k\rvert \geq 1 \quad \text{(unstable)}
> \end{cases}$$
> The three cases have a direct physical picture:
>
> | Pole location | $\lvert p_k\rvert$ | Impulse response contribution | Stability |
> |---|---|---|---|
> | Strictly inside unit circle | $< 1$ | Exponential decay: $\lvert p_k\rvert^n \to 0$ | **BIBO stable** |
> | On the unit circle | $= 1$ | Sustained oscillation (no decay): e.g., $e^{j\omega_0 n}$ | **Marginally stable** (BIBO unstable — a bounded input at resonance produces unbounded output) |
> | Outside unit circle | $> 1$ | Exponential growth: $\lvert p_k\rvert^n \to \infty$ | **Unstable** |
>
> Since $h(n)$ is a sum of such geometric terms, the whole system is BIBO stable if and only if **every** pole satisfies $\lvert p_k\rvert < 1$ — i.e., all poles lie strictly inside the unit circle $\lvert z\rvert = 1$.
>
> **Step 4 — Geometric picture in the z-plane.** The unit circle $\lvert z\rvert = 1$ plays the same role for discrete-time systems that the imaginary axis plays for continuous-time systems in the s-plane (left half-plane = stable, right half-plane = unstable). The mapping $z = e^{sT_s}$ transforms: left half-plane $\operatorname{Re}(s) < 0 \;\Longleftrightarrow\; \lvert e^{sT_s}\rvert = e^{\operatorname{Re}(s)T_s} < 1 \;\Longleftrightarrow\; \lvert z\rvert < 1$. So stability boundaries are directly analogous; the unit circle is simply the discrete-time version of the imaginary axis.
>
> **Step 5 — ROC perspective (equivalent characterization).** For a causal system, the ROC of $H(z)$ is the exterior of a disk: $\operatorname{ROC} = \left\lbrace z : \lvert z\rvert > r_{\max}\right\rbrace$ where $r_{\max} = \max_k \lvert p_k\rvert$ is the magnitude of the outermost pole. The DTFT $H(e^{j\omega})$ exists (and $h(n)$ is absolutely summable) if and only if the unit circle $\lvert z\rvert = 1$ is inside the ROC — i.e., $r_{\max} < 1$ — which is exactly the condition that all poles lie strictly inside the unit circle.
>
> **FIR special case.** An FIR filter $H(z) = \sum_{n=0}^{M} h(n) z^{-n}$ has denominator $A(z) = z^M$ (after multiplying through) — a single pole of multiplicity $M$ at the **origin** $z = 0$. Since $\lvert 0\rvert = 0 < 1$, all FIR poles are trivially inside the unit circle, so FIR filters are unconditionally stable regardless of coefficient values.



---

### 3.0.3 The Frequency Response — What the Filter Does in the Frequency Domain

The **frequency response** $H(e^{j\omega})$ is the DTFT of the impulse response:

$$\boxed{H(e^{j\omega}) = \sum_{n=-\infty}^{\infty} h(n)\, e^{-j\omega n}}$$

Equivalently, it is the transfer function $H(z)$ evaluated on the unit circle: $H(e^{j\omega}) = H(z)\big\rvert_{z = e^{j\omega}}$.

**Physical meaning**: $H(e^{j\omega})$ is the complex gain the filter applies to a pure complex sinusoid $e^{j\omega n}$. If $x(n) = e^{j\omega n}$, then:

$$y(n) = H(e^{j\omega})\, e^{j\omega n}$$

The sinusoid passes through *unchanged in shape*, multiplied only by the complex constant $H(e^{j\omega})$ — this is the defining property of an eigenfunction of an LTI system. Because real sinusoids $\cos(\omega n)$ and $\sin(\omega n)$ are superpositions of $e^{\pm j\omega n}$, the filter's effect on any sinusoidal input is completely described by $H(e^{j\omega})$.

**Decomposing the frequency response** into magnitude and phase:

$$H(e^{j\omega}) = \lvert H(e^{j\omega})\rvert\, e^{j\angle H(e^{j\omega})}$$

| Component | Definition | Physical meaning |
|---|---|---|
| **Magnitude response** | $\lvert H(e^{j\omega})\rvert$ | Gain applied to frequency $\omega$; squaring gives power gain |
| **Phase response** | $\angle H(e^{j\omega})$ | Phase shift (in radians) applied to frequency $\omega$ |
| **Group delay** | $\tau(\omega) = -\dfrac{d}{d\omega}\angle H(e^{j\omega})$ | Delay (in samples) experienced by the envelope of a narrowband signal near frequency $\omega$ |

> **Why group delay matters more than phase**: In most signal processing contexts, a constant phase shift $e^{-j\omega n_0}$ merely time-delays all frequencies equally by $n_0$ samples — perfectly acceptable. What causes waveform distortion is *frequency-dependent* delay: different frequency components arriving at different times, smearing the signal in time. Group delay $\tau(\omega)$ directly quantifies this frequency-dependent delay. A filter with **constant group delay** (linear phase response) delays all frequencies equally and therefore transmits waveforms without shape distortion — the key motivation for linear-phase FIR design.

> **Clarifying three easily confused concepts**:
>
> | Concept | Definition | Meaning |
> |---|---|---|
> | Phase response | $\angle H(e^{j\omega})$ | Phase angle (radians) added by the filter to frequency $\omega$ |
> | Phase delay | $-\dfrac{\angle H(e^{j\omega})}{\omega}$ | How many samples the **carrier** of frequency $\omega$ is delayed |
> | Group delay | $-\dfrac{d\angle H}{d\omega}$ | How many samples the **envelope** (information) near frequency $\omega$ is delayed |
>
> For signal transmission, group delay is the critical quantity because we care about the shape of the signal envelope (i.e., the information), not the phase of individual carrier cycles. Phase delay and group delay coincide only when the phase response is exactly linear.

> **What "phase response" actually means**: The phase response $\angle H(e^{j\omega})$ is the phase shift the filter applies to each frequency component. For a single-frequency input $e^{j\omega n}$, the output is
>
> $$\lvert H(e^{j\omega})\rvert \cdot e^{j(\omega n + \angle H(e^{j\omega}))}.$$
>
> This phase offset $\angle H(e^{j\omega})$ is not a one-time event at $n = 0$ - it applies uniformly across the entire time axis. Every sample of every frequency component carries this accumulated phase offset.

> **Why linear phase equals pure time delay**: Consider a signal delayed by exactly $\alpha$ samples. Each frequency component $e^{j\omega n}$ becomes $e^{j\omega(n-\alpha)} = e^{j\omega n} \cdot e^{-j\omega\alpha}$. The phase shift accumulated at frequency $\omega$ is $-\omega\alpha$ - proportional to $\omega$. This means *higher frequencies accumulate proportionally larger phase shifts*, which is precisely what a linear phase response $\angle H(e^{j\omega}) = -\alpha\omega$ describes. Linear phase and pure time delay are therefore two descriptions of the same thing.
>
> Importantly, a constant phase response (same phase shift for all frequencies) does **not** correspond to a uniform time delay. A fixed phase angle represents a shorter time delay for high-frequency components (whose period is short) and a longer time delay for low-frequency components (whose period is long). This frequency-dependent distortion is often overlooked.
>
> | Phase response shape | Group delay | Physical effect |
> |---|---|---|
> | Linear: $\angle H = -\alpha\omega$ | $\tau = \alpha$ (constant) | Pure time shift of $\alpha$ samples — waveform shape preserved ✓ |
> | Nonlinear | $\tau(\omega)$ varies with $\omega$ | Different frequencies delayed by different amounts — waveform distorted ✗ |
> | Constant (flat) | $\tau = 0$ | Zero group delay — but phase delay is frequency-dependent, causing distortion ✗ |

> **What "constant" group delay means in practice**: For a linear-phase FIR filter of length $N$, the group delay is the constant $\alpha = (N-1)/2$ samples — a fixed number determined entirely by filter length, independent of time $n$ and independent of signal content. The effect on the output signal is a rigid time-axis shift: if $x(n)$ is the input and $y(n)$ is the output, then $y(n) = x(n - \alpha)$ (ignoring magnitude shaping). This shift applies to every sample across the entire signal duration — it is not a transient startup effect. Since all frequency components are shifted by the same $\alpha$ samples, the waveform shape is exactly preserved. By contrast, an IIR filter with frequency-varying group delay $\tau(\omega)$ shifts different frequency components by different amounts; when the components recombine, their relative timing is disrupted and the waveform shape changes — distortion that persists throughout the entire signal, not just at the beginning.

**Reading the frequency response plot**: The frequency axis runs over one period $\omega \in [0, \pi]$ for a real-coefficient filter (by conjugate symmetry, $H(e^{-j\omega}) = H^{\ast}(e^{j\omega})$, so the range $[\pi, 2\pi]$ is redundant). $\omega = 0$ is DC; $\omega = \pi$ is the Nyquist frequency $f_s/2$.

**FIR frequency response — a polynomial in $e^{-j\omega}$**:

*Derivation.* Start from the general DTFT definition applied to the impulse response $h(n)$:

$$H(e^{j\omega}) \;=\; \sum_{n=-\infty}^{\infty} h(n)\, e^{-j\omega n}$$

A causal FIR filter of order $M$ has $h(n) = 0$ for $n < 0$ and $n > M$ (finite support). The infinite sum therefore collapses to a finite sum over $n = 0, 1, \ldots, M$:

$$H(e^{j\omega}) \;=\; \sum_{n=0}^{M} h(n)\, e^{-j\omega n}$$

Expanding term by term:

$$\boxed{H(e^{j\omega}) = h(0) + h(1)\,e^{-j\omega} + h(2)\,e^{-j2\omega} + \cdots + h(M)\,e^{-j\omega M}}$$

**Why "polynomial"?** Substitute $\zeta = e^{-j\omega}$:

$$H(\zeta) = h(0) + h(1)\,\zeta + h(2)\,\zeta^{2} + \cdots + h(M)\,\zeta^{M} = \sum_{n=0}^{M} h(n)\,\zeta^{n}$$

This is a standard polynomial of degree $M$ in $\zeta$. Since $\zeta = e^{-j\omega}$ lies on the unit circle, $H$ is a *trigonometric* polynomial in $\omega$ — a finite Fourier series with exactly $M+1$ terms and no infinite tail.

**Connection to the z-transform.** The z-transform of $h(n)$ is:

$$H(z) = \sum_{n=0}^{M} h(n)\, z^{-n}$$

Evaluating on the unit circle $z = e^{j\omega}$ (i.e., $z^{-1} = e^{-j\omega} = \zeta$) recovers the DTFT exactly:

$$H(e^{j\omega}) = H(z)\big|_{z=e^{j\omega}}$$

The DTFT is therefore the z-transform restricted to the unit circle. This is always valid for an FIR filter because $H(z)$ converges everywhere except possibly $z = 0$ (all poles of a FIR are at the origin).

This is a trigonometric polynomial in $e^{-j\omega}$, capable of approximating any desired magnitude shape over $[0,\pi]$ given sufficiently large $M$.

**IIR frequency response — a rational function of $e^{-j\omega}$**:

$$H(e^{j\omega}) = \frac{a_0 + a_1 e^{-j\omega} + \cdots + a_N e^{-j\omega N}}{1 + b_1 e^{-j\omega} + \cdots + b_N e^{-j\omega N}}$$

Poles near the unit circle create **resonance peaks** — the magnitude rises sharply near the pole angle. Zeros on the unit circle create **exact nulls** — the magnitude is identically zero at the zero angle. The interaction of poles and zeros shapes the frequency response with great efficiency: an IIR filter of order $N = 6$ can achieve stopband attenuation that an FIR filter would need $M \approx 100$ taps to match.

> ![Figure 3.0b](<./CourseADSP2026/Fig/Chapter_1/fig_3_0b.png>)
>
> *Figure 3.0b: Frequency response anatomy. (Top) Magnitude $\lvert H(e^{j\omega})\rvert$ in dB vs. normalized frequency $\omega/\pi \in [0,1]$; passband, transition band, and stopband regions labeled. (Bottom) Phase $\angle H(e^{j\omega})$: linear (constant-slope) for an FIR with symmetric coefficients $h(n) = h(M-n)$; nonlinear for a typical IIR and for non-symmetric FIR. Group delay $\tau(\omega) = -d\angle H/d\omega$: flat (constant $(M/2)$ samples) for a symmetric-coefficient FIR; frequency-varying for IIR and non-symmetric FIR.*
>
> **FIR design** — Hamming-windowed sinc lowpass, order $M = 48$, cutoff $\omega_c = 0.4\pi$ rad/sample. The transfer function is $H_{\mathrm{FIR}}(z) = \sum_{n=0}^{48} h(n)\,z^{-n}$. Because $h(n) = h(48-n)$, only 25 independent values exist; the full 49-tap sequence is:
>
> | $n$ | $h(n)$ | $n$ | $h(n)$ | $n$ | $h(n)$ |
> |-----|-------------|-----|-------------|-----|-------------|
> | 0 | −0.0010105 | 9 | −0.0000000 | 18 | +0.0437174 |
> | 1 | −0.0006837 | 10 | −0.0091149 | 19 | −0.0000000 |
> | 2 | +0.0008148 | 11 | −0.0069172 | 20 | −0.0711164 |
> | 3 | +0.0016603 | 12 | +0.0084310 | 21 | −0.0602652 |
> | 4 | −0.0000000 | 13 | +0.0165365 | 22 | +0.0922096 |
> | 5 | −0.0027931 | 14 | −0.0000000 | 23 | +0.3019550 |
> | 6 | −0.0022351 | 15 | −0.0241183 | **24** | **+0.4005514** |
> | 7 | +0.0028651 | 16 | −0.0180330 | — | $h(n) = h(48-n)$ |
> | 8 | +0.0058735 | 17 | +0.0219482 | — | for $n > 24$ |
>
> The zeros at $h(4), h(9), h(14), \ldots$ arise from the sinc nulls at integer multiples of $1/\omega_c$. The group delay is exactly $M/2 = 24$ samples at all frequencies.
>
> **IIR design** — 4th-order Butterworth lowpass, cutoff $\omega_c = 0.4\pi$ rad/sample, designed via the bilinear transform ($s \to \frac{2}{T}\frac{z-1}{z+1}$, $T=1$). The transfer function is:
>
> $$H_{\mathrm{IIR}}(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2} + b_3 z^{-3} + b_4 z^{-4}}{1 + a_1 z^{-1} + a_2 z^{-2} + a_3 z^{-3} + a_4 z^{-4}}$$
>
> | Coefficient | Value |
> |-------------|--------------|
> | $b_0 = b_4$ | +0.04658291 |
> | $b_1 = b_3$ | +0.18633163 |
> | $b_2$ | +0.27949744 |
> | $a_1$ | −0.78209520 |
> | $a_2$ | +0.67997853 |
> | $a_3$ | −0.18267570 |
> | $a_4$ | +0.03011888 |
>
> The numerator coefficients follow the binomial pattern $\binom{4}{k}$ (scaled), reflecting four cascaded first-order sections in the analog prototype. The denominator poles lie inside the unit circle, guaranteeing BIBO stability; their proximity to the unit circle near $\omega_c$ produces the group delay peak visible in the bottom panel.*

**The connection between poles/zeros and frequency response**: The magnitude at any frequency $\omega$ can be read geometrically from the pole-zero plot:

$$\lvert H(e^{j\omega})\rvert = \lvert a_0\rvert \cdot \frac{\prod_k \lvert e^{j\omega} - z_k\rvert}{\prod_k \lvert e^{j\omega} - p_k\rvert}$$

where $z_k$ are zeros and $p_k$ are poles. As the evaluation point $e^{j\omega}$ sweeps around the unit circle, the magnitude is the product of distances to all zeros divided by the product of distances to all poles. A pole *close to* the unit circle at angle $\omega_0$ makes the denominator small near $\omega_0$, creating a magnitude peak. A zero *on* the unit circle at angle $\omega_0$ makes the numerator zero at $\omega_0$, creating a notch.

---

### 3.0.4 FIR vs. IIR — The Fundamental Design Choice

Every filter design begins with choosing between FIR and IIR. The difference equation, impulse response, and frequency response all reflect this architectural choice:

| Property | FIR | IIR |
|---|---|---|
| Difference equation | Pure feedforward: $y(n) = \sum_{k} a_k x(n-k)$ | Feedback + feedforward: $y(n) = -\sum b_k y(n-k) + \sum a_k x(n-k)$ |
| Transfer function $H(z)$ | Polynomial (all poles at $z=0$) | Rational (poles can be anywhere) |
| Impulse response | Finite: $h(n) = 0$ for $n > M$ | Infinite: $h(n) \neq 0$ for all $n \geq 0$ |
| Stability | Unconditional (no poles on/outside unit circle possible) | Must verify all poles inside unit circle |
| Linear phase | Achievable exactly **if and only if** $h(n)$ is symmetric ($h(n)=h(M-n)$) or anti-symmetric ($h(n)=-h(M-n)$); non-symmetric FIR has nonlinear phase just like IIR | Not achievable exactly |
| Filter order for sharp cutoff | High (hundreds of taps) | Low (4–12 for Butterworth/Chebyshev) |
| Arithmetic cost per sample | $O(M+1)$ — high for sharp specs | $O(N)$ — low |
| Suitable analog prototype | No natural counterpart | Yes (Butterworth, Chebyshev, Elliptic) |
| Primary design methods | Window, Parks-McClellan, frequency-sampling | Bilinear transform, impulse invariance |
| Typical application | Audio EQ, sonar matched filtering, linear-phase requirements | Anti-aliasing, data acquisition, where order efficiency matters |

> **Why the stability conditions differ: poles, unit circle, and ROC**
>
> **FIR: why there are no poles to worry about.**
> An FIR transfer function is a finite polynomial in $z^{-1}$:
> $$H(z) = \sum_{n=0}^{M} h(n)\, z^{-n}$$
> Multiplying through by $z^M$ gives a polynomial of degree $M$ in $z$, whose only "poles" are $M$ copies at $z = 0$ (the origin). Since $\lvert 0\rvert = 0 < 1$, they are always strictly inside the unit circle - no matter what the coefficients $h(n)$ are. FIR filters have no feedback: the output depends on a finite window of past inputs and nothing cycles back. Without a feedback loop there is no mechanism to generate poles at arbitrary locations, so unconditional stability is a structural guarantee, not a property that must be verified case by case.
>
> **IIR: why poles must be strictly inside the unit circle - and not merely "off" it.**
> For a causal IIR system, each pole $p_k$ contributes a term proportional to $p_k^n$ to the impulse response $h(n)$:
>
> | Pole location | $\lvert p_k\rvert$ | Time-domain contribution | Stability verdict |
> |---|---|---|---|
> | Strictly inside unit circle | $< 1$ | $\lvert p_k\rvert^n \to 0$ - exponential decay | ✅ BIBO stable |
> | On the unit circle | $= 1$ | $\lvert p_k\rvert^n = 1$ - sustained oscillation | ⚠️ Marginally stable (BIBO unstable: a bounded sinusoidal input at the resonant frequency produces unbounded output) |
> | Outside unit circle | $> 1$ | $\lvert p_k\rvert^n \to \infty$ - exponential growth | ❌ Unstable |
>
> The critical point: **"outside the unit circle" is the worst case, not a safe one.** A pole at $\lvert p\rvert = 1.01$ already causes the output to grow without bound. "Not on the unit circle" is not sufficient - only $\lvert p_k\rvert < 1$ for every pole guarantees BIBO stability.
>
> **ROC perspective: the unified criterion.**
> The most general stability condition, valid for any LTI system (causal or not), is:
> $$\text{System is BIBO stable} \iff \text{ROC of } H(z) \text{ includes the unit circle } \lvert z\rvert=1$$
> For a **causal** system, the ROC is the exterior of a disk: $\lbrace z : \lvert z\rvert > r_{\max}\rbrace $ where $r_{\max} = \max_k \lvert p_k\rvert$ is the outermost pole magnitude. The unit circle is inside this ROC precisely when $r_{\max} < 1$ - all poles strictly inside the unit circle.
>
> For an **anti-causal** system (left-sided sequences), the ROC is the interior of a disk: $\lbrace z : \lvert z\rvert < r_{\min}\rbrace $. In that case, poles *outside* the unit circle ($\lvert p\rvert > 1$) would place the unit circle inside the ROC, making the anti-causal system stable. But this is a mathematical curiosity: anti-causal systems require future input samples, so they can only be implemented offline (e.g., `filtfilt` in MATLAB, which runs the filter forward then backward to achieve zero-phase response). In real-time signal processing, all practical filters are causal, and the condition reduces simply to: **all poles strictly inside the unit circle**.

**Practical decision guide**:
- **Choose FIR** when the application requires exactly linear phase (distortion-free signal transmission, matched filtering in sonar, image processing) or when guaranteed stability is essential and the computational cost of many taps is acceptable.
- **Choose IIR** when filter order and computational efficiency are the primary constraints, phase distortion is tolerable (or can be corrected separately with an allpass equalizer), and the filter resembles a classical analog prototype (Butterworth, Chebyshev, Elliptic).

> **Worked example**: Suppose you need a lowpass filter with passband $[0, 0.2\pi]$, stopband $[\geq 0.25\pi]$, stopband attenuation $\geq 60$ dB. Using the Kaiser formula (§3.3.2), the FIR order is approximately $M \approx (60 - 7.95)/(2.285 \times 0.05\pi) \approx 145$ taps. An equivalent Elliptic IIR filter achieves the same specifications with order $N = 5$ — a reduction of $28\times$ in coefficient count. But the IIR introduces frequency-dependent group delay; if you need to cascade it with a linear-phase processor, you must also design an allpass phase equalizer or accept the distortion.

---

**Part III: Digital Filter Structures and Design**

- <a href="#30-characterizing-discrete-time-systems" style="color: #a0a0a0;">3.0 Characterizing Discrete-Time Systems</a>
- [3.1 FIR Filter Implementations](#31-fir-filter-implementations)
- <a href="#32-iir-filter-implementations" style="color: #a0a0a0;">3.2 IIR Filter Implementations</a>
- <a href="#33-digital-filter-design" style="color: #a0a0a0;">3.3 Digital Filter Design</a>

---

## 3.1 FIR Filter Implementations

An **FIR (Finite Impulse Response)** filter of order $M$ has transfer function:

$$H(z) = \sum_{n=0}^{M} h(n)\, z^{-n} = h(0) + h(1)z^{-1} + \cdots + h(M)z^{-M}$$

All $M+1$ poles are at the origin $z=0$. FIR filters are **unconditionally stable**. They **can** achieve exactly linear phase, but only when the coefficients satisfy a symmetry condition — this is not automatic for all FIR filters.

> **Why symmetry gives linear phase.** Suppose $h(n) = h(M-n)$ (even symmetry). Factor out the centre-of-symmetry phase $e^{-j\omega M/2}$ from the frequency response:
> $$H(e^{j\omega}) = \sum_{n=0}^{M} h(n)\,e^{-j\omega n} = e^{-j\omega M/2} \underbrace{\sum_{n=0}^{M} h(n)\,e^{-j\omega(n-M/2)}}_{A(\omega)\,\in\,\mathbb{R}}$$
> Because $h(n)=h(M-n)$, each term $e^{-j\omega(n-M/2)}$ is paired with $e^{+j\omega(n-M/2)}$, so the imaginary parts cancel and $A(\omega)$ is **real**. Therefore:
> $$\angle H(e^{j\omega}) = -\frac{M}{2}\,\omega + \begin{cases} 0 & A(\omega)>0 \\ \pi & A(\omega)<0 \end{cases}$$
> The phase is strictly linear in $\omega$ (the $\pm\pi$ jump is a constant, not a function of $\omega$). Group delay:
> $$\tau(\omega) = -\frac{d}{d\omega}\angle H(e^{j\omega}) = \frac{M}{2} \quad \text{(constant, independent of }\omega\text{)}$$
> If $h(n)$ is **not** symmetric, $A(\omega)$ acquires a nonzero imaginary part that varies with $\omega$, and $\tau(\omega)$ is no longer constant — a non-symmetric FIR has frequency-varying group delay just like an IIR.

### 3.1.1 Direct Form — Transversal Filter

The output is a weighted sum of the current and past $M$ inputs:

$$y(n) = \sum_{m=0}^{M} h(m)\, x(n - m)$$

Implemented as a **tapped delay line**: a shift register of $M$ unit delays, each tap multiplied by $h(m)$, all products summed.

- Multiplications per sample: $M+1$
- Additions per sample: $M$
- Delay elements: $M$

> ![Figure 3.1](<./CourseADSP2026/Fig/Chapter_1/fig_3_1.png>)
>
> *Figure 3.1: Direct-form (transversal) FIR filter.*

**Symmetric exploitation**: When $h(n) = h(M-n)$ (the condition that also guarantees linear phase, as shown above), paired coefficients are equal, nearly halving the number of distinct multiplications.

### 3.1.2 Cascade Form

Factor $H(z)$ into real-coefficient second-order sections (biquads):

$$H(z) = h(0)\prod_{k=1}^{\lfloor M/2 \rfloor} H_k(z), \qquad H_k(z) = 1 + b_{1k}z^{-1} + b_{2k}z^{-2}$$

Complex conjugate zero pairs are combined into each real biquad. Each biquad is a 3-tap transversal FIR.

**Advantages over the direct form.**

In the direct form, $H(z)$ is expressed as a single polynomial of degree $M$. All $M$ zeros are simultaneously determined by all $M+1$ coefficients — that is, every coefficient affects every zero. When coefficients are quantized to finite precision (e.g., 16-bit fixed-point), small perturbations in any $h(k)$ shift *all* zeros, and the sensitivity of polynomial roots to coefficient perturbations grows rapidly with degree: a high-order polynomial is a numerically ill-conditioned map from coefficients to roots.

The cascade form avoids this by factoring $H(z)$ into independent biquads. Each biquad $H_k(z)$ has only **two zeros**, determined entirely by its own three coefficients $(1, b_{1k}, b_{2k})$. Quantization errors in section $k$ perturb only the two zeros of that section; all other zeros are unaffected. This is what **"coefficient sensitivity is localized to each section"** means: the ill-conditioning of a degree-$M$ polynomial is replaced by $\lfloor M/2 \rfloor$ independent degree-2 problems, each well-conditioned.

The same structure makes zero placement **directly editable**: to move a conjugate zero pair, only $b_{1k}$ and $b_{2k}$ of the corresponding biquad need to change. In the direct form, moving a single zero requires recomputing all $M+1$ coefficients by re-expanding the full polynomial.

> ![Figure 3.2](<./CourseADSP2026/Fig/Chapter_1/fig_3_2.png>)
>
> *Figure 3.2: Cascade FIR implementation.*

### 3.1.3 Recursive Realization and Comb Filter

An FIR filter can sometimes be implemented recursively via pole-zero cancellation. The classic example is the **uniform moving-average filter**:

$$h(n) = \begin{cases} \dfrac{1}{N} & 0 \leq n \leq N-1 \\ 0 & \text{otherwise} \end{cases}$$

Its transfer function factors as:

$$H(z) = \underbrace{\frac{1-z^{-N}}{N}}_{\displaystyle H_1(z):\ \text{comb filter}} \cdot \underbrace{\frac{1}{1-z^{-1}}}_{\displaystyle H_2(z):\ \text{accumulator}}$$

- $H_1(z)$: **comb filter** — $N$ zeros equally spaced at the $N$-th roots of unity
- $H_2(z)$: **first-order IIR accumulator** — pole at $z=1$ cancels the corresponding comb zero

The pole-zero cancellation preserves the FIR character, while the recursive structure reduces computation from $N$ operations to **only 2 per sample**, regardless of $N$.

**Why this works — and why the result is still FIR.**

The direct-form moving average requires computing a fresh sum of $N$ terms for every output sample. The recursive form exploits the fact that the window shifts by one sample at a time: the new sum equals the old sum, plus the new input, minus the sample that just left the window. This leads to the difference equation:

$$y(n) = y(n-1) + \frac{1}{N}\bigl[x(n) - x(n-N)\bigr]$$

which requires exactly **2 multiplications and 2 additions** per sample, independent of $N$.

A subtlety: the difference equation contains a feedback term $y(n-1)$, which would normally imply an IIR filter (infinite impulse response). The key is that $H_2(z) = 1/(1-z^{-1})$ introduces a pole at $z = 1$, but $H_1(z) = (1-z^{-N})/N$ places one of its $N$ zeros *exactly* at $z = 1$ as well. The pole and zero cancel in the product $H(z) = H_1(z) \cdot H_2(z)$, leaving a system that is mathematically equivalent to the original $N$-tap FIR — finite impulse response is preserved. In finite-precision arithmetic, this cancellation is only approximate, so care is needed; but in exact arithmetic the system is purely FIR.

**The comb filter $H_1(z)$** places $N$ zeros uniformly around the unit circle at $z = e^{j2\pi k/N}$, $k = 0, 1, \ldots, N-1$ — the $N$-th roots of unity. Its frequency response $\lvert H_1(e^{j\omega})\rvert = \lvert 1 - e^{-j\omega N}\rvert/N$ produces $N$ equally-spaced notches, the "teeth" of the comb. The zero at $k=0$ (i.e., $z=1$, DC) is the one cancelled by the accumulator pole.

### 3.1.4 Frequency-Sampling Form

When the desired DFT values $H(k)$ are specified, the transfer function is:

$$H(z) = \frac{1 - z^{-N}}{N} \sum_{k=0}^{N-1} \frac{H(k)}{1 - W_N^{-k} z^{-1}}, \qquad W_N = e^{-j2\pi/N}$$

This is a **comb filter** cascaded with a **bank of $N$ first-order resonators**, each tuned to a DFT frequency $\omega_k = 2\pi k/N$. Transition-band samples can be optimized to minimize stopband ripple.

---

**Part III: Digital Filter Structures and Design**

- <a href="#30-characterizing-discrete-time-systems" style="color: #a0a0a0;">3.0 Characterizing Discrete-Time Systems</a>
- <a href="#31-fir-filter-implementations" style="color: #a0a0a0;">3.1 FIR Filter Implementations</a>
- [3.2 IIR Filter Implementations](#32-iir-filter-implementations)
- <a href="#33-digital-filter-design" style="color: #a0a0a0;">3.3 Digital Filter Design</a>

---

## 3.2 IIR Filter Implementations

An **IIR (Infinite Impulse Response)** filter has transfer function:

$$H(z) = \frac{\sum_{k=0}^{N} a_k z^{-k}}{1 + \sum_{k=1}^{N} b_k z^{-k}}$$

IIR filters achieve sharp frequency selectivity at low order, but cannot have exactly linear phase, and stability must be explicitly ensured (all poles inside the unit circle).

### 3.2.1 Direct Form I

Implements the difference equation with two separate delay chains — one for input terms $x(n-k)$ (FIR part) and one for output feedback terms $y(n-k)$.

- Total delay elements: $2N$

> ![Figure 3.3](<./CourseADSP2026/Fig/Chapter_1/fig_3_3.png>)
>
> *Figure 3.3: Direct Form I IIR filter.*

> ![Figure 3.4](<./CourseADSP2026/Fig/Chapter_1/fig_3_4.png>)
>
> *Figure 3.4: All-pole system realization (direct form).*

### 3.2.2 Direct Form II — Canonical Form

Merge the two delay chains by sharing a single intermediate state variable $v(n)$ (distinct from the unit step $u(n)$):

$$v(n) = x(n) - \sum_{k=1}^{N} b_k\, v(n-k)$$

$$y(n) = \sum_{k=0}^{N} a_k\, v(n-k)$$

- Delay elements: $N$ — the minimum possible (**canonical form**)

**Transposed Direct Form II**: Reversing the signal flow graph (transpose) yields different accumulation order and superior finite-precision performance.

### 3.2.3 Cascade Form

Factor $H(z)$ into real-coefficient second-order sections:

$$H(z) = \prod_{k=1}^{\lfloor N/2 \rfloor} H_k(z), \qquad H_k(z) = \frac{a_{0k} + a_{1k}z^{-1} + a_{2k}z^{-2}}{1 + b_{1k}z^{-1} + b_{2k}z^{-2}}$$

Each biquad is implemented as Direct Form II. Coefficient sensitivity is localized; the format used by virtually all practical implementations (e.g., MATLAB `sos` format).

### 3.2.4 Parallel Form

Expand $H(z)$ via partial-fraction decomposition:

$$H(z) = C + \sum_{k=1}^{\lfloor N/2 \rfloor} \frac{a_{0k} + a_{1k}z^{-1}}{1 + b_{1k}z^{-1} + b_{2k}z^{-2}}$$

Each branch is an independent second-order section computed in parallel.

**Advantages**: Best finite-precision performance — round-off errors in each section do not accumulate across branches. Suitable for highly parallel hardware.

---

**Part III: Digital Filter Structures and Design**

- <a href="#30-characterizing-discrete-time-systems" style="color: #a0a0a0;">3.0 Characterizing Discrete-Time Systems</a>
- <a href="#31-fir-filter-implementations" style="color: #a0a0a0;">3.1 FIR Filter Implementations</a>
- <a href="#32-iir-filter-implementations" style="color: #a0a0a0;">3.2 IIR Filter Implementations</a>
- [3.3 Digital Filter Design](#33-digital-filter-design)

---

## 3.3 Digital Filter Design

### 3.3.1 Ideal and Practical Frequency Responses

**Ideal filter shapes** (brickwall responses):
- **Lowpass**: passband $[0, \omega_c]$, stopband $[\omega_c, \pi]$
- **Highpass**: stopband $[0, \omega_c]$, passband $[\omega_c, \pi]$
- **Bandpass**: passband $[\omega_1, \omega_2]$
- **Bandstop**: stopband $[\omega_1, \omega_2]$

**Practical filter specification**:

$$1 - \delta_1 \leq \lvert H(e^{j\omega})\rvert \leq 1 + \delta_1 \quad (\text{passband},\ \omega \leq \omega_p)$$

$$\lvert H(e^{j\omega})\rvert \leq \delta_2 \quad (\text{stopband},\ \omega \geq \omega_s)$$

In dB: passband ripple $R_p = -20\log_{10}(1-\delta_1)$ dB; stopband attenuation $A_s = -20\log_{10}(\delta_2)$ dB.

### 3.3.2 FIR Filter Design: Window Method, Frequency-Sampling Method, Kaiser Formula

FIR filters can achieve **exactly linear phase** — a critical property for distortion-free applications.

**① Window Method**

Truncate the ideal (infinite-length) impulse response $h_d(n)$ using a window $w(n)$ of length $M+1$:

$$h(n) = w(n) \cdot h_d(n), \qquad n = 0, 1, \ldots, M$$

| Window | Transition width | Peak sidelobe | Min. stopband attenuation |
|--------|-----------------|--------------|--------------------------|
| Rectangular | $0.9 \times 2\pi/M$ | $-13$ dB | 21 dB |
| Bartlett | $1.8 \times 2\pi/M$ | $-25$ dB | 25 dB |
| Hanning | $3.1 \times 2\pi/M$ | $-31$ dB | 44 dB |
| Hamming | $3.3 \times 2\pi/M$ | $-41$ dB | 53 dB |
| Blackman | $5.5 \times 2\pi/M$ | $-57$ dB | 74 dB |
| Kaiser | Adjustable via $\beta$ | Adjustable | Adjustable |

**Kaiser window**: $w(n) = I_0\!\left(\beta\sqrt{1-(1-2n/M)^2}\right) / I_0(\beta)$, where $I_0$ is the zeroth-order modified Bessel function of the first kind. The parameter $\beta$ controls the trade-off between main-lobe width and sidelobe level.

<a id="sym-delta-omega"></a>**Kaiser formula** — given stopband attenuation $A_s = -20\log_{10}\delta_2$ (dB) and normalized transition bandwidth $\Delta\omega = \omega_s - \omega_p$ (rad/sample):

$$\boxed{M \approx \frac{A_s - 7.95}{2.285\,\Delta\omega}} \qquad \text{(filter order)}$$

$$\boxed{\beta = \begin{cases}
0.1102\,(A_s - 8.7) & A_s \gt 50 \\
0.5842\,(A_s - 21)^{0.4} + 0.07886\,(A_s - 21) & 21 \leq A_s \leq 50 \\
0 & A_s \lt 21
\end{cases}}$$

Given $A_s$ and $\Delta\omega$, both $M$ and $\beta$ are fully determined.

**② Frequency-Sampling Method**

Specify the desired response at $N$ DFT frequencies and compute the IDFT to obtain $h(n)$. Transition-band samples can be optimized iteratively to minimize maximum ripple.

**③ Chebyshev (Equiripple) Approximation**

Minimizes the maximum frequency-domain error $\lVert H(e^{j\omega}) - H_d(e^{j\omega})\rVert_\infty$ over specified bands. The **Parks-McClellan algorithm** (Remez exchange) finds the optimal equiripple solution. For equal specifications, equiripple designs require lower filter order than window-based designs.

### 3.3.3 IIR Filter Design: Impulse Invariance, Bilinear Transform, Frequency Transformation

IIR filter design typically proceeds from a classical analog (continuous-time) filter prototype.

**① Impulse Invariance**

Map an analog filter $H_a(s)$ to a digital filter $H(z)$ by matching the impulse response at sample instants: $h(n) = T_s\, h_a(nT_s)$. Poles at $s_k$ in $H_a(s)$ map to poles at $z_k = e^{s_k T_s}$ in $H(z)$.

**Limitation — spectral aliasing**: The frequency response satisfies:

$$H(e^{j\omega}) = \sum_{k=-\infty}^{\infty} H_a\!\left(j\frac{\omega + 2\pi k}{T_s}\right)$$

Replicas from adjacent periods overlap. Suitable only for **lowpass and bandpass** designs where the analog prototype is sufficiently bandlimited.

**② Bilinear z-Transform**

Map $s$-domain to $z$-domain via:

$$s = \frac{2}{T_s}\cdot\frac{1-z^{-1}}{1+z^{-1}} \qquad \Longleftrightarrow \qquad z = \frac{1 + (T_s/2)\,s}{1 - (T_s/2)\,s}$$

Frequency mapping (analog $\Omega$ $\leftrightarrow$ digital $\omega$):

$$\Omega = \frac{2}{T_s}\tan\!\left(\frac{\omega}{2}\right) \qquad \Longleftrightarrow \qquad \omega = 2\arctan\!\left(\frac{\Omega T_s}{2}\right)$$

**Advantage**: No aliasing — the entire analog axis $(-\infty, +\infty)$ is compressed onto $(-\pi, \pi)$.

**Limitation — frequency warping**: The nonlinear $\Omega$-$\omega$ relationship distorts the frequency axis. Critical frequencies must be **pre-warped** before designing the analog prototype:

$$\Omega_c = \frac{2}{T_s}\tan\!\left(\frac{\omega_c}{2}\right) \qquad \text{(pre-warping)}$$

**③ Frequency Transformation Method**

Design a digital lowpass prototype $H_{lp}(z')$, then apply a digital-domain frequency transformation to obtain the target filter type:

| Transformation | Substitution | Purpose |
|---|---|---|
| Lowpass → Lowpass | $z'^{-1} \to \dfrac{z^{-1} - \alpha}{1 - \alpha z^{-1}}$ | Shift cutoff frequency |
| Lowpass → Highpass | $z'^{-1} \to -\dfrac{z^{-1} + \alpha}{1 + \alpha z^{-1}}$ | Spectral inversion |
| Lowpass → Bandpass | $z'^{-1} \to -\dfrac{z^{-2} - a_1 z^{-1} + a_2}{a_2 z^{-2} - a_1 z^{-1} + 1}$ | Frequency-axis expansion |
| Lowpass → Bandstop | $z'^{-1} \to \dfrac{z^{-2} - a_1 z^{-1} + a_2}{a_2 z^{-2} - a_1 z^{-1} + 1}$ | Notch transformation |

The parameter $\alpha$ (and $a_1, a_2$ for bandpass/bandstop) is determined by the desired cutoff frequencies.

---

### Answer to the Guiding Question

**Question.** A four-tap FIR smoother is proposed for an underwater acoustic pressure sensor: $H(z)=\frac14(1+z^{-1}+z^{-2}+z^{-3})$. Determine its tap values, number of delay elements in a direct-form realization, DC gain, gains at $\omega=\pi/2$ and $\omega=\pi$, and group delay. For a sensor input $x(n)=4+2(-1)^n$ consisting of a constant pressure offset plus sample-to-sample electronic ripple, what steady-state output remains?

**Answer.**

The FIR taps are

$$h(0)=h(1)=h(2)=h(3)=0.25,$$

so a length-4 direct form uses $4-1=3$ delay elements. Its frequency response is

$$H(e^{j\omega})=\frac14\sum_{n=0}^{3}e^{-j\omega n}.$$

At DC, all four terms add, giving $H(e^{j0})=1$. At $\omega=\pi/2$, the terms are $1,-j,-1,j$, whose sum is zero, so the gain is $0$. At $\omega=\pi$, the terms are $1,-1,1,-1$, again giving gain $0$. Because the taps are symmetric, the filter has linear phase with group delay

$$\tau_g=\frac{L-1}{2}=\frac32=1.5\ \text{samples}.$$

The constant component of $x(n)$ is multiplied by the DC gain $1$, whereas $(-1)^n$ is the $\omega=\pi$ component and is multiplied by zero. Thus, after the initial transient,

$$y(n)=4(1)+2(-1)^n(0)=4.$$

**Numerically, the taps are four copies of $0.25$, the realization needs $3$ delays, the gains at $0$, $\pi/2$, and $\pi$ are $1$, $0$, and $0$, the group delay is $1.5$ samples, and the steady output is exactly $4$.**

---

# Part IV: Special Sequences and Corresponding Filters

---

### Guiding Question

During hydrophone calibration, two causal two-tap filters are found to have identical magnitude response:

$$H_1(z)=1-2z^{-1},\qquad H_2(z)=2-z^{-1}.$$

Which filter is minimum phase? Give both zero locations, verify their equal gains at $\omega=0$ and $\omega=\pi$, and calculate the fraction of each filter's total impulse-response energy delivered in its first output sample. If low-latency transient detection favors the most front-loaded response, which filter should be used?

Ordinary magnitude-response analysis does not distinguish these filters. Part IV introduces the zero geometry, allpass/minimum-phase decomposition, and energy-delay property needed to make the choice.

---

> 📖 Textbook §2.4 (Minimum-Phase and System Invertibility, §2.4.1–§2.4.4); §2.5 (Lattice Filter Realizations)

---

**Part IV: Special Sequences and Corresponding Filters**

- [4.1 Allpass Sequences and Allpass Filters](#41-allpass-sequences-and-allpass-filters)
- <a href="#42-minimum-phase-sequences-and-minimum-phase-filters" style="color: #a0a0a0;">4.2 Minimum-Phase Sequences and Minimum-Phase Filters</a>
- <a href="#43-linear-phase-sequences-and-linear-phase-filters" style="color: #a0a0a0;">4.3 Linear-Phase Sequences and Linear-Phase Filters</a>
- <a href="#44-positive-semi-definite-sequences" style="color: #a0a0a0;">4.4 Positive Semi-Definite Sequences</a>
- <a href="#chapter-1-summary" style="color: #a0a0a0;">Chapter 1 Summary</a>

---

## 4.1 Allpass Sequences and Allpass Filters

### 4.1.1 Definition and Properties

An **allpass filter** has unit magnitude response at all frequencies:

$$\lvert H_{ap}(e^{j\omega})\rvert = 1 \quad \forall\, \omega$$

This implies:

$$H_{ap}(e^{j\omega})\, H_{ap}^{\ast}(e^{j\omega}) = 1, \qquad h_{ap}(n) \ast h_{ap}^{\ast}(-n) = \delta(n)$$

$$\boxed{H_{ap}(z)\, H_{ap}^{\ast}(1/z^{\ast}) = 1}$$

**Pole-zero structure**: For a stable rational allpass filter, every pole at $z = c_k$ (inside the unit circle) is paired with a zero at $z = 1/c_k^{\ast}$ (outside the unit circle) — the **conjugate reciprocal** location.

**First-order allpass** ($\lvert\alpha\rvert \lt 1$, $\alpha \in \mathbb{C}$):

$$H_{ap1}(z) = \frac{z^{-1} - \alpha^{\ast}}{1 - \alpha\, z^{-1}}$$

**General $N$-th order allpass**:

$$H_{ap}(z) = \prod_{k=1}^{N} \frac{z^{-1} - \alpha_k^{\ast}}{1 - \alpha_k\, z^{-1}} = \frac{z^{-N} + a_1^{\ast} z^{-N+1} + \cdots + a_N^{\ast}}{1 + a_1 z^{-1} + \cdots + a_N z^{-N}}$$

The numerator polynomial is the **conjugate-reversed** polynomial of the denominator.

> ![Figure 4.1](<./CourseADSP2026/Fig/Chapter_1/fig_4_1.png>)
>
> *Figure 4.1: Typical pole-zero patterns of a PZ (pole-zero) system, all-pass system: (a) complex-valued coefficients and (b) real-valued coefficients.*

**Use cases**: Phase equalization (correcting phase distortion without altering magnitude), building blocks in lattice filters and filter banks, Schur-Cohn stability testing.

### 4.1.2 Group Delay of Allpass Filters — Proof That Group Delay is Always Positive

The **group delay** of a filter is:

$$\tau(\omega) = -\frac{d}{d\omega}\angle H(e^{j\omega})$$

For the first-order real allpass filter

$$H_{ap}(z) = \frac{z^{-1} - \alpha}{1 - \alpha z^{-1}}$$

where $\lvert\alpha\rvert \lt 1$ and $\alpha \in \mathbb{R}$, the phase response is:

$$\angle H_{ap}(e^{j\omega}) = \omega - 2\arctan\!\left(\frac{\alpha \sin\omega}{1 - \alpha\cos\omega}\right) - \pi$$

Differentiating and negating:

$$\tau(\omega) = -\frac{d}{d\omega}\angle H_{ap}(e^{j\omega}) = \frac{1 - \alpha^2}{1 - 2\alpha\cos\omega + \alpha^2}$$

$$\boxed{\tau(\omega) = \frac{1 - \lvert\alpha\rvert^2}{\lvert 1 - \alpha e^{-j\omega}\rvert^2} \gt 0 \quad \forall\,\omega}$$

**Proof that $\tau(\omega) \gt 0$**:
- Numerator: $1 - \alpha^2 \gt 0$ since $\lvert\alpha\rvert \lt 1$
- Denominator: $\lvert 1 - \alpha e^{-j\omega}\rvert^2 \gt 0$ since the pole $\alpha$ is not on the unit circle

**General $N$-th order result**: The group delay of any stable allpass filter is always positive:

$$\tau(\omega) = \sum_{k=1}^{N} \frac{1 - \lvert\alpha_k\rvert^2}{\lvert 1 - \alpha_k e^{-j\omega}\rvert^2} \gt 0 \quad \forall\,\omega$$

This is a sum of positive terms. An allpass filter is a pure **phase-lag device**: it introduces causal group delay at every frequency without altering the magnitude response. This makes allpass filters ideal for **phase equalization**.

---

**Part IV: Special Sequences and Corresponding Filters**

- <a href="#41-allpass-sequences-and-allpass-filters" style="color: #a0a0a0;">4.1 Allpass Sequences and Allpass Filters</a>
- [4.2 Minimum-Phase Sequences and Minimum-Phase Filters](#42-minimum-phase-sequences-and-minimum-phase-filters)
- <a href="#43-linear-phase-sequences-and-linear-phase-filters" style="color: #a0a0a0;">4.3 Linear-Phase Sequences and Linear-Phase Filters</a>
- <a href="#44-positive-semi-definite-sequences" style="color: #a0a0a0;">4.4 Positive Semi-Definite Sequences</a>
- <a href="#chapter-1-summary" style="color: #a0a0a0;">Chapter 1 Summary</a>

---

## 4.2 Minimum-Phase Sequences and Minimum-Phase Filters

### 4.2.1 Definition

A causal, stable filter $H_m(z)$ is **minimum-phase** if and only if:
1. **Stable**: ROC includes the unit circle (all poles inside)
2. **Causal**: $h_m(n) = 0$ for $n \lt 0$
3. **All zeros inside or on the unit circle**

Among all causal, stable filters with the same magnitude response, the minimum-phase filter has:
- The smallest phase lag at every frequency
- The fastest energy buildup: among all causal, stable filters $H(z)$ sharing
  the same magnitude response $|H(e^{j\omega})| = |H_m(e^{j\omega})|$,
  $$\sum_{n=0}^{k}\lvert h_m(n)\rvert^2 \geq \sum_{n=0}^{k}\lvert h(n)\rvert^2 \quad \forall\, k$$
- A **causal, stable inverse** $1/H_m(z)$ (all zeros inside the unit circle → all inverse poles inside)

> ![Figure 4.2](<./CourseADSP2026/Fig/Chapter_1/fig_4_2.png>)
>
> *Figure 4.2: Pole-zero, magnitude, phase, and group-delay plots for minimum-phase, maximum-phase, and two mixed-phase systems sharing the same magnitude response — the minimum-phase system has the smallest phase lag (group delay) at every frequency.*

> ![Figure 4.3](<./CourseADSP2026/Fig/Chapter_1/fig_4_3.png>)
>
> *Figure 4.3: Impulse responses for four systems — all systems share equal total energy, and the minimum-phase system achieves the fastest energy dissipation (smallest tail energy) at every $n$.*

### 4.2.2 Theorem 1.1: Minimum-Phase / Allpass Decomposition

> **Theorem 1.1**: Any causal, stable system $H(z)$ can be **uniquely** decomposed as:
>
> $$\boxed{H(z) = H_{ap}(z) \cdot H_m(z)}$$
>
> where $H_m(z)$ is minimum-phase and $H_{ap}(z)$ is allpass.

**Proof by construction**:

Given $H(z)$ with poles $\lbrace p_k\rbrace$ (all inside the unit circle) and zeros $\lbrace z_k\rbrace$ (some possibly outside):

**Step 1** — Partition zeros:
- $\mathcal{Z}_{in} = \lbrace z_k : \lvert z_k\rvert \leq 1\rbrace$: zeros inside or on the unit circle
- $\mathcal{Z}_{out} = \lbrace z_k : \lvert z_k\rvert \gt 1\rbrace$: zeros outside the unit circle

**Step 2** — Construct $H_m(z)$:
- Assign all poles $\lbrace p_k\rbrace$ to $H_m(z)$
- Assign all zeros in $\mathcal{Z}_{in}$ to $H_m(z)$
- For each zero $c \in \mathcal{Z}_{out}$: add a zero at $1/c^{\ast}$ (its conjugate reciprocal, inside the unit circle) to $H_m(z)$

The resulting $H_m(z)$ is causal, stable, and all-zeros-inside — minimum-phase.

**Step 3** — Construct $H_{ap}(z) = H(z)/H_m(z)$:
- For each $c \in \mathcal{Z}_{out}$, $H_{ap}(z)$ inherits a zero at $c$ (outside) and a pole at $1/c^{\ast}$ (inside) - exactly one allpass factor:

  $$\dfrac{z^{-1} - c^{\ast}}{1 - c\, z^{-1}}$$

**Verification**: $\lvert H(e^{j\omega})\rvert = \lvert H_{ap}(e^{j\omega})\rvert \cdot \lvert H_m(e^{j\omega})\rvert = 1 \cdot \lvert H_m(e^{j\omega})\rvert$. The phase of $H$ exceeds that of $H_m$ by the allpass phase lag (always positive group delay). ✓

> ![Figure 4.4](<./CourseADSP2026/Fig/Chapter_1/fig_4_4.png>)
>
> *Figure 4.4: Minimum phase and all-pass decomposition.*

---

**Part IV: Special Sequences and Corresponding Filters**

- <a href="#41-allpass-sequences-and-allpass-filters" style="color: #a0a0a0;">4.1 Allpass Sequences and Allpass Filters</a>
- <a href="#42-minimum-phase-sequences-and-minimum-phase-filters" style="color: #a0a0a0;">4.2 Minimum-Phase Sequences and Minimum-Phase Filters</a>
- [4.3 Linear-Phase Sequences and Linear-Phase Filters](#43-linear-phase-sequences-and-linear-phase-filters)
- <a href="#44-positive-semi-definite-sequences" style="color: #a0a0a0;">4.4 Positive Semi-Definite Sequences</a>
- <a href="#chapter-1-summary" style="color: #a0a0a0;">Chapter 1 Summary</a>

---

## 4.3 Linear-Phase Sequences and Linear-Phase Filters

### 4.3.1 Strict and Generalized Linear Phase

A filter has **generalized linear phase** if:

$$H(e^{j\omega}) = e^{j\beta}\, e^{-j\alpha\omega}\, A(e^{j\omega})$$

where $A(e^{j\omega})$ is **real-valued** (amplitude function), $\alpha$ is the **constant group delay** (samples), and $\beta \in \lbrace 0, \pm\pi/2\rbrace$.

The z-transform satisfies (for real $h(n)$):

$$H(z) = \pm z^{-(N-1)} H(1/z)$$

If $z_0$ is a zero of $H(z)$, then $1/z_0$ is also a zero — zeros off the unit circle come in reciprocal pairs.

**Strict linear phase** ($\beta = 0$, real $h(n)$): requires **even symmetry**:

$$h(n) = h(N-1-n), \quad n = 0, 1, \ldots, N-1$$

Group delay is constant: $\tau(\omega) = \alpha = (N-1)/2$ samples.

### 4.3.2 Four Types of Linear-Phase FIR Filters

Classified by symmetry type (even or odd) and filter length (odd or even):

| Type | Symmetry of $h(n)$ | Length $N$ | Group delay $\alpha$ | Phase $\beta$ |
|------|-------------------|-----------|---------------------|--------------|
| **I** | Even: $h(n)=h(N{-}1{-}n)$ | Odd | $(N-1)/2$ (integer) | $0$ |
| **II** | Even: $h(n)=h(N{-}1{-}n)$ | Even | $(N-1)/2$ (half-integer) | $0$ |
| **III** | Odd: $h(n)=-h(N{-}1{-}n)$ | Odd | $(N-1)/2$ (integer) | $\pi/2$ |
| **IV** | Odd: $h(n)=-h(N{-}1{-}n)$ | Even | $(N-1)/2$ (half-integer) | $\pi/2$ |

**Amplitude functions** $A(e^{j\omega})$ (all real-valued):

| Type | Amplitude function $A(e^{j\omega})$ |
|------|-----------------------------------|
| I | $\displaystyle a(0) + 2\sum_{n=1}^{(N-1)/2} a(n)\cos(n\omega)$, where $a(n) = h\!\left(\tfrac{N-1}{2} - n\right)$ |
| II | $\displaystyle 2\sum_{n=1}^{N/2} b(n)\cos\!\left[\!\left(n-\tfrac{1}{2}\right)\omega\right]$, where $b(n) = h\!\left(\tfrac{N}{2} - n\right)$ |
| III | $\displaystyle 2\sum_{n=1}^{(N-1)/2} c(n)\sin(n\omega)$, where $c(n) = h\!\left(\tfrac{N-1}{2} - n\right)$ |
| IV | $\displaystyle 2\sum_{n=1}^{N/2} d(n)\sin\!\left[\!\left(n-\tfrac{1}{2}\right)\omega\right]$, where $d(n) = h\!\left(\tfrac{N}{2} - n\right)$ |

### 4.3.3 Applicable Filter Types per Class

| Type | Lowpass | Highpass | Bandpass | Bandstop | Hilbert / Differentiator |
|------|:-------:|:--------:|:--------:|:--------:|:------------------------:|
| **I** | ✓ | ✓ | ✓ | ✓ | — |
| **II** | ✓ | **✗** | ✓ | **✗** | — |
| **III** | **✗** | **✗** | ✓ | **✗** | ✓ |
| **IV** | **✗** | ✓ | ✓ | **✗** | ✓ |

**Constraints and their causes**:

- **Type II** — forced zero at $\omega = \pi$ ($z = -1$):

  Even symmetry + even $N$ implies odd $N-1$. From $H(z) = z^{-(N-1)}H(1/z)$, evaluating at $z = -1$:
  $H(-1) = (-1)^{-(N-1)}H(-1) = -H(-1) \Rightarrow H(-1) = 0$.
  Cannot implement **highpass or bandstop** filters.

- **Type III** — forced zeros at both $\omega = 0$ and $\omega = \pi$:

  Odd symmetry forces $h\!\left(\frac{N-1}{2}\right) = 0$ (center tap is zero). Evaluating $H(z)$ at $z = \pm 1$ gives $H(\pm 1) = 0$. Useful only for **bandpass**, differentiators, and Hilbert transformers.

- **Type IV** — forced zero at $\omega = 0$:

  Odd symmetry + even $N$: evaluating at $z = 1$ gives $H(1) = -H(1) \Rightarrow H(1) = 0$.
  Cannot implement **lowpass or bandstop** filters; suitable for highpass and Hilbert transformers.

- **Type I** — most general: no forced zeros at $\omega = 0$ or $\omega = \pi$; suitable for all filter types.

---

**Part IV: Special Sequences and Corresponding Filters**

- <a href="#41-allpass-sequences-and-allpass-filters" style="color: #a0a0a0;">4.1 Allpass Sequences and Allpass Filters</a>
- <a href="#42-minimum-phase-sequences-and-minimum-phase-filters" style="color: #a0a0a0;">4.2 Minimum-Phase Sequences and Minimum-Phase Filters</a>
- <a href="#43-linear-phase-sequences-and-linear-phase-filters" style="color: #a0a0a0;">4.3 Linear-Phase Sequences and Linear-Phase Filters</a>
- [4.4 Positive Semi-Definite Sequences](#44-positive-semi-definite-sequences)
- <a href="#chapter-1-summary" style="color: #a0a0a0;">Chapter 1 Summary</a>

---

## 4.4 Positive Semi-Definite Sequences

### 4.4.1 Autocorrelation Sequences and Power Spectral Non-Negativity

A sequence $r(n)$ is **Hermitian (conjugate-symmetric)** if:

$$r(n) = r^{\ast}(-n)$$

Its DTFT is **real-valued**: $R(e^{j\omega}) \in \mathbb{R}$, and its z-transform satisfies $R(z) = R^{\ast}(1/z^{\ast})$.

A Hermitian sequence is **positive semi-definite** if additionally:

$$R(e^{j\omega}) \geq 0 \quad \forall\, \omega$$

**Connection to autocorrelation**: The autocorrelation of a signal $x(n)$ is:

$$r_x(n) = \sum_{k=-\infty}^{\infty} x(k)\, x^{\ast}(k-n) = x(n) \ast x^{\ast}(-n)$$

Its DTFT is the **power spectral density**:

$$P_x(e^{j\omega}) = \lvert X(e^{j\omega})\rvert^2 \geq 0$$

Autocorrelation sequences are therefore **always positive semi-definite**. The autocorrelation matrix is:

$$\mathbf{R} = [r_x(i-j)]_{i,j}$$

It is a **Hermitian Toeplitz positive semi-definite matrix** — the central object in Wiener filtering (Chapter 6) and linear prediction (Chapter 3).

### 4.4.2 Theorem 1.2: Zero Pairing in Rational Positive Semi-Definite Sequences

> **Theorem 1.2**: Let $R(z)$ be the rational z-transform of a positive semi-definite sequence with real-valued coefficients. Then:
> 1. **Zeros on the unit circle** ($\lvert z_0\rvert = 1$): occur in **conjugate pairs** $(z_0,\, z_0^{\ast})$, each with **even multiplicity**
> 2. **Zeros off the unit circle**: occur in **quadruples** $\lbrace z_0,\; z_0^{\ast},\; 1/z_0,\; 1/z_0^{\ast}\rbrace$

**Explanation**:
- Hermitian symmetry ($R(z) = R^{\ast}(1/z^{\ast})$, real coefficients): if $z_0$ is a zero, then so are $z_0^{\ast}$, $1/z_0$, and $1/z_0^{\ast}$
- Non-negativity $R(e^{j\omega}) \geq 0$: zeros on the unit circle must have even multiplicity, otherwise $R(e^{j\omega})$ would change sign

**Spectral Factorization**: Any rational positive semi-definite sequence factors uniquely as:

$$\boxed{R(z) = \sigma^2\, H_m(z)\, H_m^{\ast}(1/z^{\ast})}$$

On the unit circle: $R(e^{j\omega}) = \sigma^2\lvert H_m(e^{j\omega})\rvert^2$, where $H_m(z)$ is **minimum-phase** (all zeros inside the unit circle). The quadruple structure $\lbrace z_0, z_0^{\ast}, 1/z_0, 1/z_0^{\ast}\rbrace$ splits as $\lbrace 1/z_0, 1/z_0^{\ast}\rbrace \to H_m(z)$ and $\lbrace z_0, z_0^{\ast}\rbrace \to H_m^{\ast}(1/z^{\ast})$.

This spectral factorization theorem is **fundamental** to:
- **Wiener filter theory** (Chapter 6): whitening the input requires the minimum-phase spectral factor
- **Linear prediction** (Chapter 3): the prediction error filter is the inverse of the spectral factor
- **Power spectral estimation** (Chapter 5): parametric spectral models exploit this structure

---

**Part IV: Special Sequences and Corresponding Filters**

- <a href="#41-allpass-sequences-and-allpass-filters" style="color: #a0a0a0;">4.1 Allpass Sequences and Allpass Filters</a>
- <a href="#42-minimum-phase-sequences-and-minimum-phase-filters" style="color: #a0a0a0;">4.2 Minimum-Phase Sequences and Minimum-Phase Filters</a>
- <a href="#43-linear-phase-sequences-and-linear-phase-filters" style="color: #a0a0a0;">4.3 Linear-Phase Sequences and Linear-Phase Filters</a>
- <a href="#44-positive-semi-definite-sequences" style="color: #a0a0a0;">4.4 Positive Semi-Definite Sequences</a>
- [Chapter 1 Summary](#chapter-1-summary)

---

## Chapter 1 Summary

| Concept | Key Property | Application |
|---------|-------------|-------------|
| DTFT | Spectrum on unit circle; $2\pi$-periodic | Frequency analysis |
| z-Transform | Generalizes DTFT to complex plane | System analysis, filter design |
| z–s mapping: $z=e^{sT_s}$ | Left half-plane $\leftrightarrow$ interior of unit circle | Analog-to-digital filter conversion |
| DFT | Sampled DTFT; finite-length | Numerical computation, FFT algorithms |
| FFT (Radix-2) | $\frac{N}{2}\log_2 N$ multiplications; $\approx 200\times$ speedup at $N=1024$ | Fast convolution, spectral analysis |
| FIR direct form | Always stable; $M+1$ taps | Baseline implementation |
| Comb + accumulator | Recursive FIR: 2 ops/sample | Efficient moving-average |
| IIR Direct Form II | $N$ delays (canonical) | Efficient IIR realization |
| IIR Parallel Form | Independent poles; best numerical stability | High-order stable filters |
| Bilinear transform | Alias-free; pre-warp critical frequencies | IIR design from analog prototype |
| Allpass filter | $\lVert H_{ap}\rVert=1$; group delay $\tau(\omega) \gt 0$ always | Phase equalization |
| Min-phase decomposition | $H(z) = H_{ap}(z)\,H_m(z)$, unique | Causal inversion, equalization |
| Linear-phase FIR | $h(n) = \pm h(N-1-n)$; four types | Distortion-free filtering |
| Type I | Even symmetry, odd $N$; no forced zeros | All filter types |
| Type II | Even symmetry, even $N$; zero at $\omega=\pi$ | Lowpass and bandpass only |
| Positive semi-definite | $R(e^{j\omega}) \geq 0$; zeros in quadruples off unit circle | Autocorrelation structure |
| Spectral factorization | $R(z) = \sigma^2 H_m(z)H_m^{\ast}(1/z^{\ast})$ | Wiener filter, linear prediction |

### Looking Ahead

This chapter reviewed **deterministic** signal and system theory. Starting in Chapter 2, the focus shifts to **random (stochastic) signals** — characterized by statistical properties (mean, autocorrelation, power spectrum) rather than exact waveforms. The spectral factorization of $P_x(e^{j\omega})$ (Theorem 1.2) and the minimum-phase/allpass decomposition (Theorem 1.1) will recur as key tools throughout the course.

---

### Answer to the Guiding Question

**Question.** During hydrophone calibration, two causal two-tap filters are found to have identical magnitude response: $H_1(z)=1-2z^{-1}$ and $H_2(z)=2-z^{-1}$. Which filter is minimum phase? Give both zero locations, verify their equal gains at $\omega=0$ and $\omega=\pi$, and calculate the fraction of each filter's total impulse-response energy delivered in its first output sample. If low-latency transient detection favors the most front-loaded response, which filter should be used?

**Answer.**

Factoring the two filters gives

$$H_1(z)=1-2z^{-1}\quad\Rightarrow\quad z_1=2,$$

$$H_2(z)=2(1-0.5z^{-1})\quad\Rightarrow\quad z_2=0.5.$$

Only $H_2$ has its zero strictly inside the unit circle, so $H_2$ is minimum phase. At DC,

$$|H_1(e^{j0})|=|1-2|=1,\qquad |H_2(e^{j0})|=|2-1|=1.$$

At the Nyquist frequency,

$$|H_1(e^{j\pi})|=|1+2|=3,\qquad |H_2(e^{j\pi})|=|2+1|=3.$$

The identity $|1-2e^{-j\omega}|=|2-e^{-j\omega}|$ confirms equality at every frequency, not just these two checks. Both impulse responses have total energy $1^2+2^2=5$. For $h_1=[1,-2]$, the first-sample energy fraction is $1/5=0.20$. For $h_2=[2,-1]$, it is $4/5=0.80$.

**Numerically, the zeros are $2$ and $0.5$; both filters have gains $1$ at DC and $3$ at $\pi$; their first-sample energy fractions are $20\%$ and $80\%$. The detector should use the minimum-phase filter $H_2$, which places four times as much of the total energy in the first sample.**

---

*End of Chapter 1*
