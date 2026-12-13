---
layout: course
---

<style>
  /* ============================================================
     Lecture index
     ------------------------------------------------------------
     One sheet, one ink, one accent.  A syllabus should read like
     a table of contents, so the seven lectures are rows in a
     single surface separated by hairlines, and hierarchy is
     carried by type alone:

       LECTURE 1   Title — semibold, ink                     ›
                   Abstract — smaller, quieter

     The sheet is assembled from the sibling <details> elements
     themselves: the first and last rows carry the rounded
     corners and the closing rule.  Colour is reserved for state
     (hover, press, focus, open), never for identity — no
     per-lecture tint, no box around the abstract.
     ============================================================ */
  .main-content {
    --lecture-ink: #111827;
    --lecture-text: #334155;
    --lecture-muted: #5f6b7a;
    --lecture-rule: #e1e6ec;
    --lecture-surface: #ffffff;
    --lecture-hover: rgba(15, 23, 42, 0.035);
    --lecture-press: rgba(15, 23, 42, 0.07);
    --lecture-accent: #1e3a8a;
  }

  .lecture-toggle {
    margin: 0;
    border: 1px solid var(--lecture-rule);
    border-bottom: 0;
    background: var(--lecture-surface);
  }

  .lecture-toggle:first-of-type {
    border-radius: 14px 14px 0 0;
  }

  .lecture-toggle:last-of-type {
    border-bottom: 1px solid var(--lecture-rule);
    border-radius: 0 0 14px 14px;
  }

  /* The index script hides the other lectures with [hidden];
     no display rule here may win over that. */
  .lecture-toggle[hidden] {
    display: none;
  }

  /* Row = label | title + abstract | disclosure mark.  The label's
     baseline sits on the title's, so the numbers read as a margin
     column instead of a second line of the title. */
  .lecture-toggle > summary {
    display: grid;
    grid-template-columns: 6.5rem minmax(0, 1fr) auto;
    column-gap: 1.6rem;
    align-items: baseline;
    margin: 0;
    padding: 1.15rem 1.6rem 1.3rem;
    border: 0;
    border-radius: inherit;
    background: transparent;
    cursor: pointer;
    list-style: none;
    -webkit-tap-highlight-color: transparent;
    transition: background-color 140ms ease-out;
  }

  .lecture-toggle > summary::-webkit-details-marker {
    display: none;
  }

  .lecture-toggle > summary:hover {
    background-color: var(--lecture-hover);
  }

  /* Press feedback fires on pointer-down, not on release. */
  .lecture-toggle > summary:active {
    background-color: var(--lecture-press);
    transition-duration: 60ms;
  }

  .lecture-toggle > summary:focus-visible {
    outline: 2px solid var(--lecture-accent);
    outline-offset: -2px;
  }

  /* The label of a row and the term of a syllabus fact are the
     same small-caps mark; only their placement differs. */
  .lecture-label,
  .course-facts dt {
    color: var(--lecture-muted);
    font-size: 0.72em;
    font-weight: 600;
    line-height: 1.3;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    font-variant-numeric: tabular-nums lining-nums;
    white-space: nowrap;
  }

  .lecture-label {
    grid-column: 1;
    grid-row: 1 / span 2;
  }

  .lecture-title {
    grid-column: 2;
    grid-row: 1;
    color: var(--lecture-ink);
    font-size: 1.16em;
    font-weight: 600;
    line-height: 1.3;
    letter-spacing: -0.006em;
    text-wrap: balance;
    transition: color 140ms ease-out;
  }

  .lecture-toggle > summary:hover .lecture-title {
    color: var(--lecture-accent);
  }

  /* The abstract is prose, not a callout: no fill, no rule, just a
     quieter size and ink on a comfortable measure. */
  .lecture-intro {
    grid-column: 2;
    grid-row: 2;
    max-width: 36em;
    margin-top: 0.4rem;
    color: var(--lecture-text);
    font-size: 0.92em;
    font-weight: 400;
    line-height: 1.6;
    letter-spacing: 0.003em;
    text-wrap: pretty;
  }

  /* Disclosure mark: a chevron that points where the row leads —
     right while closed, down once open. */
  .lecture-toggle > summary::after {
    content: "";
    box-sizing: border-box;
    grid-column: 3;
    grid-row: 1;
    align-self: start;
    width: 0.6rem;
    height: 0.6rem;
    margin-top: 0.72rem;
    border-right: 1.5px solid var(--lecture-muted);
    border-bottom: 1.5px solid var(--lecture-muted);
    transform: rotate(-45deg);
    transition:
      transform 200ms cubic-bezier(0.2, 0, 0, 1),
      border-color 140ms ease-out;
  }

  .lecture-toggle > summary:hover::after {
    border-color: var(--lecture-accent);
  }

  .lecture-toggle[open] > summary::after {
    transform: rotate(45deg);
  }

  /* Open: the row's chrome falls away and the same three parts
     become the chapter head of the lecture, set on the page itself
     above the lecture's own cards. */
  .lecture-toggle[open] {
    margin: 0 0 2.5rem;
    border: 0;
    background: transparent;
  }

  .lecture-toggle[open] > summary {
    grid-template-columns: minmax(0, 1fr) auto;
    padding: 0.25rem clamp(28px, 3.5vw, 46px) 1.5rem;
  }

  /* With no surface to tint, the title and the chevron carry the hover. */
  .lecture-toggle[open] > summary:hover,
  .lecture-toggle[open] > summary:active {
    background-color: transparent;
  }

  .lecture-toggle[open] .lecture-label {
    grid-column: 1;
    grid-row: 1;
    margin-bottom: 0.45rem;
  }

  .lecture-toggle[open] .lecture-title {
    grid-column: 1;
    grid-row: 2;
    font-size: 1.5em;
    letter-spacing: -0.012em;
  }

  .lecture-toggle[open] .lecture-intro {
    grid-column: 1;
    grid-row: 3;
    margin-top: 0.6rem;
  }

  .lecture-toggle[open] > summary::after {
    grid-column: 2;
    grid-row: 2;
    margin-top: 1.02rem;
  }

  /* ============================================================
     Course title and syllabus
     ------------------------------------------------------------
     One index-only card above the sheet: the course title (the
     card that used to open every lecture) with the syllabus set
     directly beneath it.  It belongs to the collapsed list and
     steps aside when a lecture is opened.
     ============================================================ */
  .course-index-card[hidden] {
    display: none;
  }

  /* Air between the title's rule and the first line of the syllabus. */
  .course-index-card > p {
    margin-top: 2.2rem;
  }

  /* Facts: term and value, on the label column of the rows.  The
     values line up with the Topic column of the schedule below. */
  .course-facts {
    display: grid;
    grid-template-columns: 7.5rem minmax(0, 1fr);
    align-items: baseline;
    column-gap: 1.6rem;
    row-gap: 0.55rem;
    margin: 0;
  }

  .course-facts dd {
    margin: 0;
    color: var(--lecture-ink);
  }

  /* Schedule: the page's three-line table.  The lecture number column
     is as wide as the term column above plus the cell's own padding,
     so Topic starts where the values do, and the outer padding goes
     so the table shares their left edge.  The scroll container is a
     safety net for very narrow screens. */
  .course-schedule {
    margin-top: 1.9em;
    overflow-x: auto;
  }

  .course-schedule table {
    margin: 0;
  }

  .course-schedule th:first-child,
  .course-schedule td:first-child {
    width: calc(7.5rem + 1.6rem - 1em);
    padding-left: 0;
    white-space: nowrap;
  }

  .course-schedule th:nth-child(2),
  .course-schedule td:nth-child(2) {
    width: 40%;
  }

  .course-schedule th:last-child,
  .course-schedule td:last-child {
    padding-right: 0;
  }

  /* Narrow screens (the layout's own mobile breakpoint): the label
     moves above the title, and the chevron stays in the top-right
     corner of the row. */
  @media screen and (max-width: 768px) {
    .lecture-toggle > summary {
      grid-template-columns: minmax(0, 1fr) auto;
      column-gap: 1rem;
      padding: 1rem 1.15rem 1.15rem;
    }

    .lecture-label {
      grid-column: 1;
      grid-row: 1;
      margin-bottom: 0.25rem;
    }

    .lecture-title {
      grid-column: 1;
      grid-row: 2;
    }

    .lecture-intro {
      grid-column: 1 / span 2;
      grid-row: 3;
    }

    .lecture-toggle > summary::after {
      grid-column: 2;
      grid-row: 1;
      margin-top: 0.34rem;
    }

    .lecture-toggle[open] > summary {
      padding: 0.25rem 18px 1.25rem;
    }

    /* The schedule drops its Topic column — the rows below already
       carry the titles — so the chapters keep a readable width
       without a sideways scroll. */
    .course-schedule th:nth-child(2),
    .course-schedule td:nth-child(2) {
      display: none;
    }

    .course-schedule th:first-child,
    .course-schedule td:first-child {
      width: 3.5rem;
    }

    /* Facts stack: the term above its value. */
    .course-facts {
      grid-template-columns: minmax(0, 1fr);
      row-gap: 0.1rem;
    }

    .course-facts dd {
      margin-bottom: 0.7rem;
    }
  }

  @media (prefers-color-scheme: dark) {
    .main-content {
      --lecture-ink: #f3f4f6;
      --lecture-text: #c3ccd8;
      --lecture-muted: #8d98a6;
      --lecture-rule: #2d333b;
      --lecture-surface: #181c22;
      --lecture-hover: rgba(255, 255, 255, 0.04);
      --lecture-press: rgba(255, 255, 255, 0.08);
      --lecture-accent: #93c5fd;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .lecture-toggle > summary,
    .lecture-toggle > summary::after,
    .lecture-title {
      transition: none;
    }
  }
</style>

<!-- Course title and syllabus in one card.  The title card that used to open
     every lecture now sits once, above the collapsed list, and carries the
     syllabus with it.  The layout's slide script leaves this section alone (it
     only groups the Markdown inside the lectures), so it is written out here. -->
<section class="lecture-slide slide-level-1 course-index-card" markdown="1">

# Modern Digital Signal Processing

This course develops the statistical and adaptive signal-processing methods that build on an undergraduate course in digital signal processing. It moves from a review of discrete-time signals and systems, through the analysis of random signals, linear prediction, parametric signal models, and power-spectrum estimation, to optimum linear filtering (Wiener and Kalman filters) and adaptive filtering (LMS, RLS, and tracking).

**One record, seven lectures.** Every lecture looks at the same noisy record and takes something different from it. Let the tour play, or move the slider to stop at a lecture.

{% include figures/course-map.html %}

<dl class="course-facts">
  <dt>Instructor</dt>
  <dd>Yiwei Wang</dd>
  <dt>Institution</dt>
  <dd>Southeast University</dd>
  <dt>Term</dt>
  <dd>2027</dd>
  <dt>Textbook</dt>
  <dd>Manolakis, Ingle, Kogon — <em>Statistical and Adaptive Signal Processing</em>, Artech House, 2005</dd>
  <dt>Prerequisite</dt>
  <dd>Undergraduate digital signal processing</dd>
</dl>

<div class="course-schedule" markdown="1">

| Lecture | Topic | Textbook chapters |
|:--|:--|:--|
| 1 | Discrete-Time Signal Processing Undergraduate DSP Review | Ch. 1 (Introduction) · Ch. 2 (Fundamentals of Discrete-Time Signal Processing) |
| 2 | Analysis of Discrete Random Signals | Ch. 3 (Random Variables, Vectors, and Sequences) · §3.5 (Whitening and Innovations) · §3.6 (Principles of Estimation Theory) · §4.1–§4.3 (Linear Signal Models) · §2.4 (Spectral Factorization) |
| 3 | Linear Prediction and Lattice Filters | §6.5 (Linear Prediction) · Ch. 7 (Algorithms and Structures for Optimum Linear Filters, §7.1–§7.7) · §9.2.3 (Maximum Entropy Method / Burg Method) · §9.4.2 (Speech Modeling) |
| 4 | Linear Signal Modeling and Parametric Spectral Estimation | Ch. 4 (Linear Signal Models) · Ch. 9 (Signal Modeling and Parametric Spectral Estimation, §9.1–§9.4) |
| 5 | Power Spectrum Estimation | Ch. 5 (Nonparametric Power Spectrum Estimation) · §9.2 (AR Spectral Estimation) · §9.3 (Pole-Zero Models) · §9.5 (Minimum-Variance Spectrum Estimation) · §9.6 (Harmonic Models and Frequency Estimations) |
| 6 | Optimum Linear Filtering, Wiener Filters and Kalman Filters | Ch. 6 (Optimum Linear Filters, §6.1–§6.10) · §7.8 (Kalman Filter Algorithm) |
| 7 | Adaptive Filters, LMS, RLS, and Tracking | Ch. 10 (Adaptive Filters, §10.1–§10.8) |

</div>

**How the ideas connect.** Each lecture's concepts sit on one spine, and a line runs from a concept to the concept that builds on it — sometimes in the next lecture, sometimes several lectures later. Point at a concept to trace its links; click it to open that part of the lecture.

{% include figures/concept-map.html %}

</section>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 1</span><span class="lecture-title">Discrete-Time Signal Processing Undergraduate DSP Review</span><span class="lecture-intro">This lecture reviews the core tools of undergraduate digital signal processing, including discrete-time signals, transforms, systems, filtering, and stability. It prepares the notation and intuition needed for the statistical and adaptive methods used later in the course.</span></summary>

{% include_relative CourseADSP2026/lecture_1.md %}

</details>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 2</span><span class="lecture-title">Analysis of Discrete Random Signals</span><span class="lecture-intro">This lecture introduces random signals from a signal-processing perspective, focusing on stationarity, correlation, covariance, power spectra, and spectral factorization. These ideas provide the probabilistic foundation for prediction, estimation, and optimum filtering.</span></summary>

{% include_relative CourseADSP2026/lecture_2.md %}

</details>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 3</span><span class="lecture-title">Linear Prediction and Lattice Filters</span><span class="lecture-intro">This lecture studies how future or missing signal samples can be estimated from past observations using linear prediction. It also develops lattice filter structures and related algorithms that are central to speech modeling, spectral analysis, and adaptive filtering.</span></summary>

{% include_relative CourseADSP2026/lecture_3.md %}

</details>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 4</span><span class="lecture-title">Linear Signal Modeling and Parametric Spectral Estimation</span><span class="lecture-intro">This lecture connects random signal behavior with compact parametric models such as AR, MA, and ARMA processes. It emphasizes how model assumptions lead to practical spectral estimation methods and how residual analysis helps judge model quality.</span></summary>

{% include_relative CourseADSP2026/lecture_4.md %}

</details>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 5</span><span class="lecture-title">Power Spectrum Estimation</span><span class="lecture-intro">This lecture focuses on estimating power spectra from finite data records. It compares nonparametric and model-based approaches, highlighting the trade-offs among resolution, variance, bias, data length, and prior modeling assumptions.</span></summary>

{% include_relative CourseADSP2026/lecture_5.md %}

</details>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 6</span><span class="lecture-title">Optimum Linear Filtering, Wiener Filters and Kalman Filters</span><span class="lecture-intro">This lecture develops optimum linear filtering as a framework for estimation, denoising, prediction, and tracking. It covers Wiener filtering and Kalman filtering, showing how second-order statistics and state-space models lead to principled signal estimates.</span></summary>

{% include_relative CourseADSP2026/lecture_6.md %}

</details>

<details class="lecture-toggle" markdown="1">
<summary><span class="lecture-label">Lecture 7</span><span class="lecture-title">Adaptive Filters, LMS, RLS, and Tracking</span><span class="lecture-intro">This lecture explains how filters can learn and update from streaming data when signal statistics are unknown or changing. It introduces adaptive filtering algorithms such as LMS and RLS, with attention to convergence, stability, tracking, and practical implementation.</span></summary>

{% include_relative CourseADSP2026/lecture_7.md %}

</details>

<script>
  document.addEventListener("DOMContentLoaded", function () {
    const lectureToggles = Array.from(document.querySelectorAll(".lecture-toggle"));
    const indexCards = Array.from(document.querySelectorAll(".course-index-card"));

    function showOnly(openLecture) {
      lectureToggles.forEach(function (lecture) {
        lecture.hidden = Boolean(openLecture && lecture !== openLecture);
      });
      indexCards.forEach(function (card) {
        card.hidden = Boolean(openLecture);
      });
    }

    lectureToggles.forEach(function (lecture) {
      const summary = lecture.querySelector("summary");

      /* A lecture opened from the list starts at its own header: the
         index above it is taller than one screen.  A deep link (a hash
         in the URL) opens without a pointer or key press, and the
         layout scrolls to its target itself — so only a user-initiated
         open scrolls. */
      let openedByUser = false;
      summary.addEventListener("pointerdown", function () {
        openedByUser = true;
      });
      summary.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          openedByUser = true;
        }
      });

      lecture.addEventListener("toggle", function () {
        const byUser = openedByUser;
        openedByUser = false;

        if (lecture.open) {
          showOnly(lecture);
          if (byUser) {
            window.scrollTo(0, 0);
          }
          return;
        }

        const openLecture = lectureToggles.find(function (item) {
          return item.open;
        });
        showOnly(openLecture);
      });
    });

    /* A deep link opens its lecture while the page is still parsing:
       the layout's hash support sets details.open before this script's
       listeners exist, and the toggle event it fires is already past
       by the time they are attached.  Sync the state once here, so a
       refreshed deep link still hides the rest of the index exactly
       like a click does.  With no lecture open this unhides everything
       — the plain-load state — and changes nothing. */
    const initiallyOpen = lectureToggles.find(function (lecture) {
      return lecture.open;
    });
    showOnly(initiallyOpen);
  });
</script>
