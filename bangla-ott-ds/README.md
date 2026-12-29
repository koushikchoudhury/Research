# Bangla OTT data science · হইচই-style streaming platform

Recommendation system, churn prediction and content analytics for a **Bengali-first streaming
service**, built around [hoichoi](https://www.hoichoi.tv) as the case study: a Kolkata-based platform whose
audience spans West Bengal, Bangladesh and the diaspora, with a catalogue led by original web series
(Byomkesh, Eken Babu, Mandaar, Mohanagar, Karagar …).

> **Unofficial portfolio project.** Title names in `data/seed/` come from public listings. Every viewer,
> play and subscription is **simulated**; no number here is real hoichoi data.

| Module | What it answers | Highlights |
|---|---|---|
| 🎬 Recommendations | "What should this viewer watch next?" | Popularity, region-aware trending, item-KNN, implicit ALS (NumPy), BPR (PyTorch), Bangla text embeddings, tuned hybrid with cold-start fallback |
| 📉 Churn | "Who will not renew, and why?" | Features 7 days before renewal (no leakage), logistic + gradient boosting, calibration, lift, risk deciles, per-subscriber explanation |
| 📊 Content analytics | "Which titles earn their budget?" | Title scorecard, acquisition titles, retention lift, genre trends by region, Durga Puja / Eid effects, daypart heatmap, release decay, content map |
| 🧪 A/B lab | "Did the new row work? How many users do we need?" | Power / sample size, CUPED, SRM check, bootstrap, retention-offer uplift targeting |
| 💬 Ki dekhbo? | Conversational discovery in Bangla, Banglish or English | Retrieval-grounded LLM chat, provider switch (none / Ollama / OpenRouter / Gemini / Groq / OpenAI / Anthropic), hallucination guard |

```mermaid
flowchart LR
    S[Seed titles<br/>public listings] --> C[Catalogue<br/>real + synthetic]
    C --> SIM[Viewer simulator<br/>regions · festivals · binge · renewals]
    SIM --> EV[(plays · subscriptions · users)]
    EV --> R[Recommenders<br/>ALS · KNN · BPR · content · hybrid]
    EV --> CH[Churn features<br/>LR · GBM]
    EV --> CA[Content analytics]
    R --> AB[A/B lab]
    CH --> AB
    C --> NLP[Bangla NLP<br/>TF-IDF / e5 embeddings]
    NLP --> R
    NLP --> BOT[Ki dekhbo? chat]
    R --> BOT
    R & CH & CA & AB & BOT --> APP[Streamlit app]
```

## Quick start (Windows, VS Code, Git Bash; no conda)

```bash
cd bangla-ott-ds
python -m venv .venv
source .venv/Scripts/activate          # Git Bash   (cmd: .venv\Scripts\activate)
pip install -r requirements.txt
pip install -r requirements-extra.txt  # optional: PyTorch BPR, sentence-transformers, pytest

python scripts/run_pipeline.py         # ~1 min: simulate 12k viewers, train, write artifacts/
streamlit run app/Home.py
pytest -q                              # 22 tests
```

`python scripts/run_pipeline.py --small` runs in a few seconds. In VS Code, pick the `.venv` interpreter
(Ctrl+Shift+P → *Python: Select Interpreter*).

## Results on the simulated platform

12,000 viewers · 600 titles (43 real seed titles + synthetic) · 1 year (Jul 2025 – Jun 2026) ·
1.37 M plays · 59.6 k billing periods.

**Recommendations** (train on 11 months, test on the next 28 days, 4,000 viewers; NDCG@10)

| Model | All | Cold start (< 3 titles) | Warm | Recall@10 | Catalogue coverage | BD content shown to BD viewers |
|---|---|---|---|---|---|---|
| Popularity | 0.060 | 0.047 | 0.061 | 0.079 | 6 % | 14 % |
| Region popularity | 0.065 | **0.065** | 0.065 | 0.085 | 13 % | 85 % |
| Item-KNN | 0.074 | 0.046 | 0.076 | 0.100 | 28 % | 26 % |
| ALS (NumPy) | 0.082 | 0.030 | 0.087 | 0.108 | 52 % | 47 % |
| BPR (PyTorch) | 0.060 | 0.047 | 0.061 | 0.082 | 100 % | 55 % |
| Content (Bangla TF-IDF) | 0.050 | 0.021 | 0.052 | 0.066 | 100 % | 51 % |
| **Hybrid** | **0.086** | **0.066** | **0.088** | **0.112** | 38 % | 53 % |

Hybrid weights are tuned on an earlier validation window (ALS 0.65, item-KNN 0.30, region trending 0.05);
new viewers fall back to regional trending. A global "most popular" row would show Bangladesh viewers only
14 % Bangladeshi titles, even though half their watch-time goes to them.

**Churn** (time split: train on earlier renewals, test on 13.7 k later ones, base rate 10.4 %)

| Model | ROC-AUC | PR-AUC | Lift in top 10 % |
|---|---|---|---|
| Logistic regression | 0.753 | 0.344 | 3.7× |
| Gradient boosting | 0.750 | 0.334 | 3.7× |
| Baseline: days since last watch | 0.683 | 0.278 | 3.3× |

Both models are well calibrated (top decile predicted 38 %, observed 38 %). Strongest drivers: low
completion rate, low recent watch-time, short tenure and acquisition channel (telco-bundle and
paid-social sign-ups churn more).

**A/B lab**: on a simulated recommendation-row test with a true lift of about 6 %, the raw difference was
not significant (p = 0.13); CUPED removed 42 % of the variance and found it (p = 0.004). A retention offer
sent only to the three riskiest deciles (here also the ones that respond most) earns about 19× the net
value of offering it to everyone.

**Content**: Durga Puja days cut Bengal viewing by about 20 % after a +20 % pre-Puja release surge; Eid
lifts Bangladesh and diaspora viewing by about 40 %; Bangladesh viewers split their time 51/49 between
Bangladeshi and Indian productions, Kolkata viewers 18/82.

These numbers describe the simulator, not hoichoi. They show the methods behave sensibly when the
ground truth is known.

## How the simulator works

`src/bangla_ott/data/simulate.py` gives every viewer:

* a **region** (Kolkata, rest of West Bengal, Bangladesh, rest of India, diaspora) that shapes genre taste
  (Kolkata → detectives and literary adaptations, Bangladesh → gritty thrillers) and a preference for
  content made in their own country;
* an activity level, price sensitivity, plan (monthly / quarterly / annual), acquisition channel and device.

Each day a subscriber may open the app (weekends, festivals, a series in progress and satisfaction raise
the odds). They continue a series, often binge several episodes, or pick a new title by taste match,
quality, newness and trending. Badly matched titles get abandoned, which lowers satisfaction. At renewal,
churn rises with low recent watch-time, long gaps, low satisfaction and price sensitivity, and falls when a
series is unfinished. Churned viewers can be won back around festivals and big releases. Latent variables
(`latent_*` columns, `quality_latent`) are for diagnostics only and are never used as features.

## Project layout

```
bangla-ott-ds/
├── data/seed/hoichoi_seed_titles.csv   43 real titles: Bengali name, format, country, genre tags, synopsis
├── src/bangla_ott/
│   ├── config.py                       regions, plans, channels, simulation knobs
│   ├── data/      calendar.py (festivals) · catalog.py · simulate.py · movielens.py (public proxy)
│   ├── nlp/       bangla.py (normalise, tokenise, stem) · embed.py (TF-IDF or multilingual-e5)
│   ├── recsys/    models.py · bpr_torch.py · evaluate.py
│   ├── churn/     features.py · model.py
│   ├── content/   analytics.py
│   ├── experiments/ ab.py
│   ├── genai/     llm.py (provider switch) · assistant.py (Ki dekhbo?) · insights.py (weekly brief)
│   └── pipeline.py
├── scripts/   run_pipeline.py · download_movielens.py · fetch_tmdb.py
├── app/       Home.py (navigation) · views/ (6 pages, Bengali UI) · ui.py (theme, generated posters, icons)
├── tests/     22 pytest tests
└── Dockerfile
```

## Using real or public data

* **Real titles**: `python scripts/fetch_tmdb.py` (free `TMDB_API_KEY`) adds years and overviews to the
  seed titles for review.
* **Real behaviour**: `python scripts/download_movielens.py` downloads MovieLens (ml-latest-small) and runs
  the same recommenders on it. That validates the code on real people, though in a different domain.
* **Platform data**: anything shaped like `events` (`user_id, item_id, ts, day, minutes, completed`),
  `subscriptions` and `catalog` runs through `pipeline.run` unchanged.

## The app

A Bengali-first, mostly visual Streamlit app: KPI cards with line icons, Plotly charts instead of tables,
and a poster card for every title. The posters are original SVG artwork generated in `app/ui.py` from
each title's genre (colour palette and an abstract motif) and its Bengali name; no real poster or logo is
used. Hovering a poster shows its Bengali synopsis.

## Live public data for the real titles

Everything about viewers is simulated, but the real hoichoi titles can show real public signals, fetched
live by the app and cached for 6 hours:

* **YouTube** (`src/bangla_ott/live/youtube.py`): views, likes and comments of each title's trailers,
  read from the uploads of hoichoi's official India and Bangladesh channels. Set `YOUTUBE_API_KEY`
  (Google Cloud, YouTube Data API v3). A refresh costs well under 100 quota units of the 10,000 a day.
* **TMDB** (`src/bangla_ott/live/tmdb.py`): rating, votes, popularity, year and synopsis. Set
  `TMDB_API_KEY` (free). This product uses the TMDB API but is not endorsed or certified by TMDB.

They appear on the Overview ("Real buzz") and in Content → "Real buzz (live)". Without keys these
sections are hidden, the app looks exactly as before, and nothing is called. Trailers are matched to titles by name, so a very
short title (e.g. "Hello") can occasionally pick up an unrelated trailer.

## GenAI: Ki dekhbo?

```bash
export LLM_PROVIDER=openrouter OPENROUTER_API_KEY=...  # or ollama / gemini / groq / openai / anthropic; default "none"
streamlit run app/Home.py                     # page "Ki dekhbo?"
```

The bot detects Bangla script, Banglish or English and parses genre, country and format words
(`goyenda`, `ভূত`, `Bangladesh-er`, `সিনেমা` …). It retrieves candidates with Bangla text search plus the
viewer's hybrid scores, then lets the LLM choose and explain only from those candidates. A post-check
rejects any reply that names a catalogue title outside the list and falls back to a template answer.
Hosted providers are capped at `LLM_DAILY_LIMIT` calls per day for the whole app (default 40); after that
the app answers from retrieval alone, so a shared public link cannot run up a bill or exhaust a free quota.
It also holds a conversation (`src/bangla_ott/genai/conversation.py`): "aro dao" / "more" brings five
new titles for the same request; "series na, film" or "shudhu bangladesher" changes only that part of
the previous request; "Byomkesh kemon?" answers about that title with five similar ones; moods such as
"mon kharap" map to genres; greetings and thanks get a short reply; a vague "ki dekhbo?" is answered
with a question and mood chips. All of this works without an LLM; with one, the replies read more
naturally and the LLM is told what was already shown.

The weekly brief on the Home page works the same way: pandas computes the numbers, and the LLM only
writes them up.

## Deploy

* **Streamlit Community Cloud**: on share.streamlit.io choose *Create app → Deploy a public app from
  GitHub*, repository `koushikchoudhury/Research`, branch `main` (or `feature/bangla-ott-ds` before merging),
  main file path `bangla-ott-ds/app/Home.py`. Dependencies are read from `app/requirements.txt` (next to the
  entrypoint). On first load the app builds a small simulation (about 10 s). Put `LLM_PROVIDER` and a key in
  *Advanced settings → Secrets*; see `.streamlit/secrets.toml.example`.
* **Docker**: `docker build -t bangla-ott . && docker run -p 8501:8501 bangla-ott`

## Honest limitations

* The simulator encodes my assumptions about Bengali viewers. Models can only rediscover what it puts
  in, so the results show that the methods work, not facts about hoichoi's audience.
* Genre tags for the seed titles are approximate, and synthetic titles' synopses are templated.
* Retention lift is associational (stratified by region, plan and engagement), not causal.
* The retention-offer response curve is assumed, and the "uplift" policy is chosen on the same simulated
  experiment it is scored on.
