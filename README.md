# Supply Chain Delivery Performance Analysis
### End-to-End Data Analysis & Predictive Modeling — Python | Pandas | Scikit-learn

**Author:** Krish Patel
**Dataset:** DataCo Global Supply Chain (180,519 order records, 2015–2018)
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Imbalanced-learn

---

## 1. Executive Summary (The 60-Second Version)

A global e-commerce company was breaking its delivery promises — and didn't know how badly, where, or why.

I analyzed **172,765 completed orders** and found that **54.7% arrived later than promised**. The problem was not seasonal, not regional, and not caused by any customer group. It was **structural**: the company's delivery promises — especially on premium shipping — were physically unachievable by its own operations. First Class shipments, the most expensive option customers can buy, missed their promised window **100% of the time** — every single one of 26,513 orders.

The good news: the lateness is shallow. **90% of all delays are 3 days or less, and the single most common outcome is exactly 1 day late** (31% of all orders). This means the fastest fix is not a warehouse overhaul — it is re-baselining the delivery promise by roughly one day, which alone could cut the late rate by more than half.

I also built a machine learning model that **flags high-risk orders at the moment they are placed** — before shipping — catching **75% of future late deliveries** with **79% precision**, so the business can intervene (upgrade shipping, adjust the promise, or proactively notify the customer) instead of apologizing after the fact.

**Key Findings:** the company doesn't have a shipping speed problem as much as a *promising* problem — and both the diagnosis and an early-warning system now exist to fix it.

---

## 2. Business Context & Problem

The company operates a global e-commerce platform selling sporting goods, fitness equipment, outdoor gear, footwear, and apparel across multiple international regions.

**The core problem:** actual shipping times frequently deviate from the scheduled delivery windows shown to customers at checkout. Every missed promise:

- **Erodes customer trust** — customers plan around the date they were given;
- **Threatens order profitability** — late orders drive refunds, support costs, and churn;
- **Undermines the checkout experience** — the business cannot make reliable commitments to buyers at the point of purchase.

**The five questions this project answers:**

| # | Question | Section |
|---|----------|---------|
| 1 | How bad is delivery performance today, across every dimension? | 5.1 |
| 2 | What is the financial exposure created by delays? | 5.4 |
| 3 | Which operational factors are actually driving lateness? | 5.2 |
| 4 | Can we predict which orders will be late — *before* they ship? | 6 |
| 5 | What should the business do about it? | 7 |

---

## 3. The Data (In Plain English)

The raw dataset is a record of every ordered item over three years — 180,519 rows and 53 columns. Each row captures one item in one order: what was bought, who bought it, where it was going, how it was paid for, when it was ordered, when it actually shipped, how many days shipping was *promised* to take, how many days it *really* took, and how much profit the item made or lost.

Think of it as the company's entire order diary, with both the promise and the reality written side by side — which is exactly what makes the analysis possible: **for every single order, we can compare what was promised against what happened.**

---

## 4. Methodology — What I Did and Why

*(Written so a non-technical reader can follow every step.)*

### Step 1 — Audit the data before trusting it
Before drawing any conclusion, I profiled the dataset: its size, duplicates, and missing information. Findings: zero duplicate records, but several columns that were completely empty or contained sensitive personal data (customer emails, street addresses — and, remarkably, a plain-text password column).

### Step 2 — Clean deliberately, and document every cut
I removed 29 of the 53 columns, each for one of four stated reasons:

1. **Empty or constant** — a column that is blank in every row (like `Product Description`), or identical in every row, can never explain anything.
2. **Personal/sensitive data** — emails, passwords, names, addresses. These predict nothing and holding them is a privacy liability. Dropping them is both good analytics and good governance.
3. **Duplicated information** — two columns carrying the exact same numbers under different names; one is enough.
4. **Wrong altitude for the question** — city-level geography was set aside in favor of region-level, keeping the analysis focused.

I also **excluded ~7,750 canceled orders**. A canceled order was never delivered, so it can be neither "on time" nor "late" — leaving them in would distort every percentage in the report. Defining *what counts as a valid observation* is one of the most consequential decisions in any analysis, and it's stated here explicitly so any reviewer can challenge it.

### Step 3 — Build the measurements that answer the question
The raw data doesn't directly contain "was this order late?" — I engineered it:

- **Processing Time** = actual ship date − order date
- **Delay** = actual days − promised days *(positive = late, zero = on time, negative = early)*
- **Is Delayed** = yes/no flag for every order
- **Order month / weekday / hour** — extracted from timestamps to test for time patterns
- **Profitability flag** — every order classified Profit / Loss / Break-even

One engineered number — **Delay** — *is* the business problem, quantified. Everything downstream is built on it.

### Step 4 — Measure, then diagnose
With clean data and honest metrics, I computed headline KPIs, then systematically broke the late-delivery rate down by **six operational dimensions** (shipping mode, region, customer segment, department, payment type, order status), drilled into the worst regions factor-by-factor, and tested for time-of-year / day-of-week / hour-of-day patterns.

A key methodological choice: I compared **rates, not counts**. The biggest shipping class will always have the most late orders simply because it has the most orders — what identifies a *broken* process is the *percentage* late within each group.

### Step 5 — Predict
Finally, I trained a machine learning model (Random Forest) to estimate each order's lateness risk **using only information available at the moment the order is placed** — no hindsight allowed. Details in §6.

---

## 5. Key Findings

### 5.1 Delivery performance is far worse than anyone should tolerate — and remarkably consistent

| KPI | Value |
|---|---|
| Orders analyzed | 172,765 |
| **Late deliveries** | **94,523 (54.7%)** |
| On-time or early | 45.3% |
| Most common single outcome | **Exactly 1 day late (31% of all orders)** |
| 90% of delays are within | **3 days** |
| Total profit on the book | $7.5M |
| Profit sitting on late orders ("at risk") | $2.1M |

More than half of everything the company ships arrives after the promised date. Yet the delays are *shallow* — the distribution collapses quickly after +1 day. A system that is late by one day, over half the time, everywhere, is not experiencing bad luck. **It is making promises calibrated one day too tight.**

### 5.2 The bottleneck is the promise, not the geography

Breaking the late rate down by six dimensions produced one dominant signal:

| Shipping Mode | Promised days | Late rate |
|---|---|---|
| **First Class** | 1 | **100%** |
| Second Class | 2 | 79.8% |
| Same Day | 0 | 47.9%* |
| Standard Class | 4 | 39.8% |

*\*Same Day is definition-sensitive: the dataset's day-counter marks 47.9% late, while raw timestamps show those orders shipping the same calendar day (0% late). Every other mode agrees exactly across both definitions. Surfacing this ambiguity — rather than silently picking a number — is part of the analysis.*

The **premium modes customers pay extra for are the least reliable** — First Class fails almost every time. Meanwhile region, customer segment, department, and payment type all cluster near the ~55% average: no region is dramatically worse, no customer group is being uniquely failed. Drilling into individual regions confirmed the same story — within every region, shipping mode tops the list of drivers.

**Translation for the business:** you are selling a 1-day promise that your operation delivers in 2+ days, worldwide, consistently. Customers paying the most are being disappointed the most.

### 5.3 Delays are structural, not seasonal

The late rate is essentially **flat (~53–56%) across all twelve months, all seven weekdays, and all 24 ordering hours**. A flat line is a finding: it *eliminates* explanations. This is not a holiday-surge problem, a Monday-backlog problem, or a night-shift problem — so hiring seasonal staff or rebalancing shifts will not fix it. The cause is baked into the promise-setting process itself, which is consistent with §5.2.

### 5.4 The financial picture — reported honestly

Two facts, stated carefully:

1. **$2.1M of profit currently sits on late orders.** This is *revenue at risk* — profit earned on transactions where the customer experience was broken — not yet a realized loss.
2. **Per-order profit is roughly flat across delay lengths** (~$21–22 average whether an order is early, on time, or 4 days late). In this dataset, a delay does not directly shrink that order's margin.

The true cost of lateness — churned customers, lost repeat purchases, support burden — is **not recorded in this data**, and I flag that explicitly rather than manufacturing a scary number. Separately, **~19% of all orders lose money outright** (32,295 orders), which is an independent profitability problem worth its own investigation.

*Why this framing matters: an analysis is only as credible as its most honest number. Overstating the financial impact would be noticed by any competent stakeholder and would discredit the genuinely alarming operational findings.*

### 5.5 The delay distribution — the single most actionable chart

| Delay | Share of orders |
|---|---|
| 2 days early | 12.1% |
| 1 day early | 12.0% |
| Exactly on time | 21.2% |
| **1 day late** | **31.0%** |
| 2 days late | 15.9% |
| 3 days late | 3.9% |
| 4 days late | 3.9% |

If the promised window were widened by just one day (or operations sped up by one day), the late rate would fall from **54.7% to roughly 24%** — cutting broken promises by more than half with a single calibration change.

---

## 6. Predictive Model — An Early-Warning System for Late Orders

**Goal:** stop apologizing after the fact; flag risky orders **at checkout**, while there is still time to act.

**How it works (plain English):** the model is a *Random Forest* — several hundred decision trees, each a flowchart of simple yes/no questions ("Is the shipping mode First Class?", "Is the promised window under 2 days?"), each trained on a different random slice of history. To score a new order, every tree votes late/on-time and the majority wins. Many simple opinions, averaged, beat any single complicated one.

**Discipline applied (the part that makes it trustworthy):**

- **No hindsight.** The model sees only what exists when the order is placed: shipping mode, promised days, product category, customer segment, region, payment type, order month and hour. Actual shipping time is deliberately excluded — including it would produce a model that looks perfect and is useless (a mistake known as *data leakage*).
- **Honest examination.** 20% of orders were held back entirely during training and used only for final evaluation — the model is graded on orders it has never seen.
- **Balanced training.** Because late orders outnumber on-time ones, the training data was rebalanced (SMOTE) so the model genuinely learns both outcomes instead of defaulting to "everything is late."

**Results on unseen orders:**

| Metric | Score | What it means for the business |
|---|---|---|
| Accuracy | 74% | Correct 3 times out of 4 (vs. 57% for naively flagging everything) |
| **Precision** | **79%** | When the model raises a flag, it's right 4 times out of 5 — intervention effort is rarely wasted |
| **Recall** | **75%** | 3 out of 4 future late deliveries are caught before they happen |

**How it would be used:** score every order at checkout. High-risk orders get one of three treatments — a more realistic date shown to the customer, a proactive shipping upgrade, or an early notification. The precision/recall balance can be tuned to the cost of intervention: cheap interventions (an email) justify casting a wider net; expensive ones (courier upgrades) justify a stricter threshold. **That threshold is a business decision the model hands to management, not a technical constant.**

---

## 7. Recommendations

1. **Re-baseline the delivery promise — immediately and cheaply.** Add one day to scheduled windows (or match promises to observed capability per mode). Expected effect: late rate drops from ~55% to ~24% with zero operational change. Under-promise, over-deliver.
2. **Fix or reprice First Class.** A premium product that fails 100% of the time is a refund machine and a trust destroyer. Either invest in genuinely achieving 1-day fulfillment or stop selling it as such.
3. **Deploy the risk model at checkout.** Route the ~top-quartile riskiest orders to proactive treatment. Start with the cheapest intervention (customer notification) and measure the effect on satisfaction and repeat purchase.
4. **Stand up a weekly on-time-delivery KPI.** 54.7% late went unmeasured long enough to become normal. Track on-time %, by shipping mode, at leadership level.
5. **Open a second investigation into the 19% of orders that lose money.** Out of scope here, but $32K+ loss-making orders is a standalone margin project.
6. **Start capturing the data that would price the cost of lateness** — refunds, support tickets, and repeat-purchase behavior linked to order IDs — so the next iteration of this analysis can replace "profit at risk" with a true cost figure.

---

## 8. Limitations & Intellectual Honesty

Stated openly, because every real analysis has them:

- **Customer-impact cost is unmeasured.** The data contains no refunds, churn, or satisfaction signals, so the financial impact of delays is bounded ("$2.1M at risk"), not precisely priced.
- **One-factor-at-a-time drill-downs can double-count** overlapping causes (e.g., if a region's orders skew toward First Class, both factors look guilty). The Random Forest partially addresses this by weighing all factors simultaneously.
- **The model's 74% accuracy has headroom.** With carrier data, warehouse workload, and inventory levels — none present in this dataset — accuracy would likely improve materially.
- **Delays cluster at 1–2 days, so the model predicts *lateness*, not *severity*.** A regression on delay length is a natural next step.

---

## 9. Project Skills Demonstrated

| Area | Specifics |
|---|---|
| Data wrangling | Loading with encoding handling, deduplication audit, missing-value profiling, principled column/row exclusion with documented rationale |
| Data governance | Identification and removal of PII (emails, passwords, addresses) |
| Feature engineering | Date arithmetic, delay construction, categorical flags, calendar decomposition |
| Analysis | KPI design, rate-vs-count reasoning, multi-dimensional bottleneck detection, region-level root-cause drill-down, time-series pattern testing |
| Visualization | Multi-panel dashboards, dual-axis charts, ordered categoricals, selective annotation |
| Machine learning | Leakage-aware feature selection, frequency encoding, stratified train/test split, SMOTE class balancing, Random Forest classification, precision/recall trade-off framing |
| Communication | Executive summary, honest uncertainty statements, business-framed recommendations |

---

*Analysis notebook: `Supply_Chain_Analysis.ipynb` · Dataset: `DataCoSupplyChainDataset.csv` (DataCo Global, public dataset)*
