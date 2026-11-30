# 📰 Fake News Verification using NLP
AI501 – Natural Language Processing project. A multi-page Streamlit app that checks whether news content is
**true or false by verifying its claims against evidence**, not by judging writing style.
Inputs: text, web link, YouTube link / transcript, image / newspaper clipping, PDF, video.

## How the verdict is produced
1. **Claim extraction** – picks the checkable factual sentences (names, numbers, dates, events).
2. **Evidence retrieval** – Google Fact Check API (optional), curated fact base, Wikipedia, recent news. Satire/fake sites are never used as proof.
3. **NLI verification** – `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (trained on MNLI, FEVER-NLI, ANLI) decides if each evidence sentence supports or contradicts the claim. A grounding check makes sure the claim's names/numbers really appear in the evidence.
4. **Decision** – weighted evidence → claim verdict (SUPPORTED / REFUTED / DISPUTED / UNVERIFIED) → article verdict (LIKELY REAL / LIKELY FAKE / MIXED / UNVERIFIED / SATIRE), with every source shown.

The old word-based model (ISOT, Logistic Regression) is kept only as a *weak supporting signal*.

## Project structure
```
fake_news_detector/
├── Home.py                         run this
├── pages/  1_Detect  2_Style_Analysis  3_Model_Performance  4_Dataset_Insights  5_History  6_About
├── src/
│   ├── claims.py        claim extraction
│   ├── evidence.py      fact-check / knowledge base / Wikipedia / news retrieval
│   ├── verifier.py      NLI verification + decision rules
│   ├── source_check.py  domain credibility          factcheck.py  Google Fact Check API
│   ├── extract.py       link / YouTube / image OCR / PDF / video -> text
│   ├── predict.py train.py data_loader.py preprocess.py   (writing-style helper)
│   └── ui.py config.py history.py
├── data/   knowledge_base.csv  source_credibility.csv  eval_claims_sample.csv  (+ True.csv, Fake.csv)
├── scripts/ evaluate_verifier.py  prepare_liar.py  make_sample_data.py
├── models/ results/            created automatically
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate                       # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt             # torch is large; CPU is enough
streamlit run Home.py
```
**The first verification downloads the NLI model (about 700 MB) and needs internet.** Evidence search also needs internet.

## Recommended extras
- **Fact Check API (free, strongest evidence):** key at https://developers.google.com/fact-check/tools/api, then
  `set FACTCHECK_API_KEY=your_key` (Windows) or `export FACTCHECK_API_KEY=your_key` (Linux/Mac) before starting.
- **Image OCR:** install Tesseract (Windows: https://github.com/UB-Mannheim/tesseract/wiki, add to PATH; Linux: `sudo apt install tesseract-ocr`).
- **Writing-style helper:** download the Kaggle "Fake and Real News Dataset", put `True.csv` and `Fake.csv` in `data/`, then press Train/Retrain on the Model Performance page.
- **Add your own facts / sources:** edit `data/knowledge_base.csv` and `data/source_credibility.csv`.

## Evaluate with a proper dataset
```bash
# 1. get LIAR (search "LIAR dataset UCSB liar_dataset.zip"), unzip, then:
python scripts/prepare_liar.py path/to/test.tsv
# 2. run the whole pipeline on 200 labelled claims (the --no-kb flag keeps the test honest)
python scripts/evaluate_verifier.py --csv data/eval_claims.csv --limit 200 --no-kb
```
Results appear on the **Model Performance** page. Expect modest numbers on LIAR (political claims are hard and many
are UNVERIFIED); report them honestly together with the "decided" share.

## Verdict meanings
| Verdict | Meaning |
|---|---|
| LIKELY REAL | Most checked claims are backed by independent evidence, none contradicted |
| LIKELY FAKE | Checked claims are contradicted by evidence (or the site is a known fabricator) |
| MIXED | Some claims supported, others contradicted or disputed |
| UNVERIFIED | Not enough evidence found. This is not the same as false |
| SATIRE | The source is a satire site |

## Notes
- Thresholds (`NLI_MIN_PROB`, `DECIDE_MIN`, `GROUND_MIN`, source `TRUST` weights) are in `src/config.py`.
- Only text is verified for images and videos; photo manipulation and deepfakes are not detected (see About page).


## Important: how the verdict works

The detector now makes its REAL/FAKE assessment from extracted factual claims and
retrieved evidence. It does **not** classify a story as fake because the transcript
contains negative, angry, emotional, or sensational words. Sentiment and the
TF-IDF writing-style model are shown only as separate research signals.

- Each claim is checked against fact-check results, the curated knowledge base,
  Wikipedia/reference material, and recent news search results.
- An ordinary news claim needs corroboration from at least two distinct publisher
  domains. Repeated/syndicated stories from one domain count once.
- A claim with insufficient evidence is marked `UNVERIFIED`, not `FAKE`.
- `LIKELY REAL`, `LIKELY FAKE`, and `MIXED` are evidence-based summaries, not
  guarantees. Always open the cited evidence and inspect its date and context.
- A channel or website reputation is shown separately; a source label alone does
  not determine the story's factual verdict.

## YouTube transcript limitation

YouTube may block automated transcript retrieval from some networks, VPNs, or
shared Wi-Fi. This is a platform/network restriction, not a fake-news result.
When that happens, open the video in YouTube, choose **Show transcript**, copy
the transcript into the app's **Video → Paste transcript** field, and analyse it.
You can also upload a supported video/audio file (Whisper and FFmpeg are needed
for local transcription). A video URL alone does not guarantee that captions
are publicly accessible.

## First run and external services

The first verification run downloads the configured Hugging Face NLI model and
needs an internet connection. News search and Wikipedia are external services
and may occasionally be unavailable or rate-limited. The optional Google Fact
Check API requires `FACTCHECK_API_KEY`. If sources cannot be reached, the app
should return `UNVERIFIED` rather than infer a verdict from writing tone.

## AI web-search judge (free)
1. Get a free key at https://aistudio.google.com/apikey
2. Copy `.env.example` to `.env`, paste it after `GEMINI_API_KEY=`
3. `pip install google-genai`, then restart Streamlit.
The AI (Gemini with Google Search) searches the internet and answers REAL or FAKE with reasons and sources.
Without a key the app falls back to the offline evidence check.
