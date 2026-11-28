# Machine Learning Systems

An 11-part article series on what it actually takes to build, deploy, and maintain machine learning systems in production. It is based on *Designing Machine Learning Systems* by Chip Huyen (O'Reilly, 2022).

## Why this series exists

Most ML education stops at the model: train it, evaluate it on a clean test set, report an accuracy number. In production, the model is a small part of the system. Most of the engineering effort goes into everything around it: data pipelines, labeling, features, evaluation, deployment, monitoring, retraining, infrastructure, and the people who use and are affected by the system.

This series is for learners who have studied machine learning and built projects but haven't yet had to answer the questions that come up the moment a model serves real users. How do I get clean data flowing reliably? What happens when production data stops looking like training data? How do I deploy without breaking things? Why did a model that looked great offline fail in the real world?

Each article expands one chapter of the book with plain-English explanations, extra concepts, real industry examples, runnable code, and a worked end-to-end scenario. The aim is to show how a practicing ML engineer thinks, not just what the algorithms do.

## What's in each article

Every article in the series has been expanded, fact-checked, and rebuilt as a self-contained HTML page with the same layout and design.

- **Plain-English explanations with concrete examples.** Every concept is explained from first principles and tied to a realistic scenario: a fraud model, a recommender, a loan approval system, a ride-sharing ETA model.
- **Visual diagrams.** 122 hand-built SVG diagrams across the series show mechanisms, not just labels: how data flows, what changes between two options, what a shift or a feedback loop actually looks like. Several charts are drawn from the real outputs of the code.
- **Runnable code with real outputs.** 67 code examples. Every printed output was produced by running the code, not written by hand. Timing results depend on the machine and are labeled as such.
- **Verified facts and sources.** Claims about real companies, papers, and incidents were checked against primary or reputable sources. 73 footnotes give the details, and each article ends with a source list. Earlier claims that couldn't be verified were corrected or removed.
- **A "putting it together" scenario.** Each article ends with a step-by-step project showing how its ideas combine, followed by key takeaways.
- **A readable, vibrant design.** Wide content column, numbered section headings, callout boxes for warnings, collapsible footnotes, and highlighted code outputs. Each page works offline as a single HTML file.

## Reading schedule

The articles build on each other and are best read in order, one per day. Concepts introduced early (training-serving skew, natural labels, data leakage, slice-based evaluation) come back and compound in later articles.

Add the published link for each article in the last column once it's live.

| Day | Article | Topics covered | Article URL |
|:---:|---------|----------------|-------------|
| 1 | [The reality of ML in production](https://shikharkumar13.github.io/ML_System_Design/1.%20The%20Reality%20of%20ML%20in%20Production.html) | What an ML system really is; when to use ML (and when not to); real-world use cases; research vs. production; ML systems vs. traditional software; why an ML system is never "done" | _Add URL_ |
| 2 | [How ML systems are actually built](https://shikharkumar13.github.io/ML_System_Design/2.%20How%20ML%20Systems%20Are%20Actually%20Built.html) | Business goals vs. ML metrics; the four requirements (reliability, scalability, maintainability, adaptability); the iterative process; framing problems as classification or regression; objective functions and decoupling objectives; mind vs. data | _Add URL_ |
| 3 | [Data engineering for ML](https://shikharkumar13.github.io/ML_System_Design/3.%20Data%20Engineering%20for%20ML.html) | Data sources; formats (JSON, CSV, Parquet, row- vs. column-major); data models (relational, document, graph); OLTP vs. OLAP; ETL vs. ELT; dataflow through databases, services, and real-time transport; batch vs. stream processing | _Add URL_ |
| 4 | [Training data](https://shikharkumar13.github.io/ML_System_Design/4.%20Training%20Data.html) | Sampling (random, stratified, weighted, reservoir, importance); hand labels, natural labels, and feedback loops; weak supervision, semi-supervision, transfer and active learning; class imbalance, ROC vs. PR curves, resampling, focal loss; data augmentation and mixup | _Add URL_ |
| 5 | [Feature engineering](https://shikharkumar13.github.io/ML_System_Design/5.%20Feature%20Engineering.html) | Learned vs. engineered features; missing values (MNAR, MAR, MCAR); scaling and robust scaling; binning; the hashing trick; feature crosses; positional embeddings; data leakage and its six common causes; feature importance and generalization | _Add URL_ |
| 6 | [Model development and offline evaluation](https://shikharkumar13.github.io/ML_System_Design/6.%20Model%20Development%20and%20Evaluation.html) | The four phases of model development; six model selection tips and learning curves; ensembles (bagging, boosting, stacking); experiment tracking with MLflow; debugging (overfit one batch); distributed training; AutoML; baselines, behavioral tests, calibration, confidence, slice-based evaluation, Simpson's paradox | _Add URL_ |
| 7 | [Deployment: where the model meets reality](https://shikharkumar13.github.io/ML_System_Design/7.%20Deployment.html) | Serving a model with FastAPI; four deployment myths; batch vs. online prediction; unifying batch and streaming features; model compression (low-rank factorization, distillation, pruning, quantization); cloud vs. edge; ONNX and model compilers; ML in the browser | _Add URL_ |
| 8 | [Data distribution shifts and monitoring](https://shikharkumar13.github.io/ML_System_Design/8.%20Monitoring%20and%20Continual%20Learning.html) | Why ML systems fail; edge cases; degenerate feedback loops and exploration; covariate shift, label shift, concept drift; detecting shifts with KS tests and sliding windows; addressing shifts; operational and ML-specific monitoring; feature validation; tracing; alert fatigue; monitoring vs. observability | _Add URL_ |
| 9 | [Continual learning and testing in production](https://shikharkumar13.github.io/ML_System_Design/9.%20Continual%20Learning%20and%20Testing.html) | Champion vs. challenger; catastrophic forgetting and replay; stateless vs. stateful training; measuring the value of fresh data; challenges (labels, evaluation, algorithms); the four stages of continual learning; shadow deployment, A/B testing, canary releases, interleaving, and bandits | _Add URL_ |
| 10 | [ML infrastructure and tooling](https://shikharkumar13.github.io/ML_System_Design/10.%20ML%20Infrastructure.html) | How much infrastructure you need; storage and compute (FLOPS vs. utilization, memory); cloud vs. owned hardware; development environments and containers; cron, schedulers, orchestrators, and workflow tools; ML platforms (deployment, model store, feature store, point-in-time joins); build vs. buy | _Add URL_ |
| 11 | [The human side of ML systems](https://shikharkumar13.github.io/ML_System_Design/11.%20The%20Human%20Side%20of%20ML%20Systems.html) | UX for probabilistic systems (consistency, "mostly correct" outputs, smooth failing); domain experts and team structure; case studies (UK exam grading algorithm, Strava heatmap); responsible AI framework; proxy bias; privacy and compression trade-offs; model cards; series conclusion | _Add URL_ |

## Hands-on demos by article

A selection of what the code in each article demonstrates:

| Article | Demos (all outputs from real runs) |
|:-------:|------------------------------------|
| 1 | A hand-written rule vs. a decision tree that learns the rule from data; a silent failure when an upstream feature changes units |
| 2 | Turning raw scores into class probabilities; how log loss punishes confident mistakes; combining decoupled quality and engagement objectives |
| 3 | Row- vs. column-major access speed; CSV vs. Parquet file sizes; a sliding-window streaming feature |
| 4 | Reservoir sampling fairness; stratified splits; the accuracy paradox; ROC AUC vs. PR AUC on imbalanced data; focal loss; importance reweighting |
| 5 | Missing-not-at-random bias; robust scaling with outliers; hashing collisions; random vs. chronological splits; a leaky feature caught by permutation importance |
| 6 | Learning curves; ensemble voting math; MLflow tracking; a PyTorch shape bug caught by overfitting one batch; baselines; monotonic constraints; calibration; Simpson's paradox |
| 7 | A FastAPI prediction service; batch vs. online cost; training-serving skew; low-rank factorization, distillation, pruning, and quantization; ONNX export and int8 quantization; vectorization |
| 8 | A feedback loop simulation; covariate shift vs. label shift vs. concept drift; KS test pitfalls; cumulative vs. sliding windows; feature validation; tracing; alert fatigue |
| 9 | Catastrophic forgetting and replay; stateless vs. stateful training; data freshness; running statistics; A/B test sample sizes; canary rollback; interleaving vs. A/B; Thompson sampling bandits |
| 10 | Compute-bound vs. memory-bound operations; model memory needs; cloud vs. owned break-even; a dependency-aware DAG runner; an MLflow model registry; point-in-time joins |
| 11 | Prediction churn between retrains; timeouts with a fallback model; proxy bias in lending; differential privacy noise on small groups; pruning harming a rare class; re-identification from an "anonymized" heatmap |

## Running the code

The code examples are short and self-contained. Copy any snippet into a Python file or notebook and run it. Some examples in Articles 7 and 11 build on a setup snippet shown earlier in the same article.

- Python 3.10 or newer
- Core libraries: `numpy`, `pandas`, `scipy`, `scikit-learn`
- Used in specific articles: `torch` (6, 7, 11), `mlflow` (6, 10), `fastapi` and `httpx` (7), `onnx` and `onnxruntime` (7), `skops` (10)

```bash
pip install numpy pandas scipy scikit-learn torch mlflow fastapi httpx onnx onnxruntime skops
```

Results that measure speed (latency, throughput, GFLOPS) will differ on your machine. Everything else should match the printed outputs when run with the same seeds and library versions.

## Repository structure

```
README.md
ml-systems-article-1.html   ... ml-systems-article-11.html   # the full, expanded articles (read these)
ml-systems-article-1.md     ... ml-systems-article-11.md     # earlier, shorter drafts in Markdown
```

The HTML files are the current versions of the series. The Markdown files are earlier drafts kept for reference; they don't include the expanded explanations, diagrams, code, or corrections.

## Source material

This series is an explanatory companion to:

> Huyen, Chip. *Designing Machine Learning Systems: An Iterative Process for Production-Ready Applications.* O'Reilly Media, 2022.

Each article corresponds to one chapter of the book (Article *n* covers Chapter *n*). It is meant as supplementary reading that expands the book's ideas for learners newer to production ML, not as a replacement for the original. If you find this series useful, read the full book.

## Who this is for

- ML and data science practitioners who have completed coursework or built models but haven't shipped a production system
- Software engineers moving into ML-related roles who need production-systems context rather than algorithms
- Anyone preparing for ML system design or MLOps interviews

## License and attribution

This series is original written content created as a study companion. It is not affiliated with or endorsed by Chip Huyen or O'Reilly Media. The underlying concepts are credited to the source book; the explanations, examples, diagrams, code, and scenarios are original. Third-party facts and figures are cited in each article's footnotes and source list.

---

*Found an error or have feedback? Open an issue or a pull request.*
