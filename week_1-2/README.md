# Week 1–2 : Python, Git & Foundations

This folder is a short report of the foundations the project is built on. I
already had my Python and Git basics clear before the programme started, so
(with the mentor's go-ahead) Weeks 1 and 2 are combined into this single folder
as a written summary rather than code. The hands-on code begins in `week3/`.

---

## 1. Python Basics

The whole project is written in Python, so the relevant fundamentals are:

- **Core types & control flow** — `int`, `float`, `str`, `bool`, lists, dicts,
  tuples, sets; `if/elif/else`, `for`, `while`, comprehensions.
- **Functions** — defining reusable functions, default and keyword arguments,
  return values. The data generator is essentially one function per anomaly type.
- **Modules & imports** — splitting code into files, `import`, `from ... import`.
- **File handling** — reading/writing files; here we read a YAML config and write
  CSV datasets.
- **Randomness** — `random` and `numpy.random`, and crucially **seeding**
  (`random.seed`, `np.random.seed`) so that synthetic data is reproducible.

## 2. Git & GitHub Workflow

The workflow used throughout this repo:

- `git init` → set local `user.name` / `user.email`.
- Stage and commit in **logical chunks** (`git add`, `git commit -m "..."`) so
  the history tells a story rather than one giant dump.
- Connect a remote (`git remote add origin ...`) and `git push`.
- A `.gitignore` keeps private/generated files out of the repo (here it excludes
  my personal notes and internal docs).
- Meaningful commit messages and a clean history are part of the midterm rubric.

## 3. Pandas & NumPy Basics

These two libraries do almost all the heavy lifting:

- **NumPy** — fast numeric arrays and vectorised math; the random distributions
  (`np.random.normal`, `np.random.uniform`) that make synthetic events look
  realistic.
- **Pandas** — the `DataFrame` is the central data structure. Key operations I
  rely on in Weeks 3–4:
  - `read_csv` / `to_csv` for dataset I/O,
  - `groupby` for per-user computations,
  - `rolling(window)` for rolling-window statistics,
  - `diff`, `shift`, `transform`, `merge` for time-delta and feature joins,
  - `value_counts`, `describe`, `corr` for EDA.

## 4. Understanding Anomaly Detection

**Anomaly detection** is the task of finding data points that deviate
significantly from "normal" behaviour. In a financial/trading platform the
normal stream is logins, trades, deposits and withdrawals; anomalies are the
suspicious patterns we care about — account takeover, money laundering, bots,
market manipulation, etc.

Two things make this problem hard and interesting:
- Anomalies are **rare** (here ~5–6% of events) — the data is very imbalanced.
- "Normal" is **per-user**: a 50,000 trade volume might be routine for one user
  and a huge red flag for another. That is exactly why we engineer per-user
  features (rolling stats, z-scores) in Week 4.

## 5. Project Overview & Objectives

**AnomX** builds an end-to-end pipeline that mimics how a real trading platform
monitors suspicious activity:

```
Synthetic data → Feature engineering → Classical ML → Deep learning
              → Streaming simulation → FastAPI serving → Explainable alerts
```

The midterm (this submission) covers the first two stages: generating a
realistic synthetic dataset and turning raw events into model-ready behavioural
features, with EDA to build intuition before any model is trained.

## 6. Documentation Practices

Conventions followed across this repo:
- A README in every folder explaining **what** the code does and **why**.
- Docstrings and section comments inside each script.
- A central `configs/config.yaml` so parameters (seed, dataset size, rolling
  windows) live in one place instead of being scattered as magic numbers.
- A top-level README that ties all the weeks together.
