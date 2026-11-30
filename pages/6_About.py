import streamlit as st
from src import ui

ui.setup("About", "ℹ️")
st.title("ℹ️ About this project")

st.markdown("""
### Problem
Fake news is often judged by how it *sounds*. A well-written lie sounds professional, and a true story told
emotionally sounds suspicious. This project therefore checks whether the **claims are supported by evidence**.

### Pipeline
| Stage | Technique |
|---|---|
| Input handling | Web scraping (BeautifulSoup), YouTube transcripts, OCR (Tesseract), PDF parsing (pypdf) |
| Claim extraction | Sentence splitting + check-worthiness scoring (names, numbers, dates, reporting verbs); opinions and questions are skipped |
| Evidence retrieval | Google Fact Check API (optional), curated fact base (TF-IDF retrieval), Wikipedia API, news search (DuckDuckGo) |
| Source credibility | Editable domain list: trusted / satire / fabricated. Satire and fake sites are never used as evidence |
| Claim verification | **NLI** (DeBERTa-v3 trained on MNLI + FEVER-NLI + ANLI): does the evidence entail or contradict the claim? |
| Safety check | A claim is only SUPPORTED if its names and numbers appear in the evidence sentence |
| Decision | Weighted evidence per claim → claim verdict → final verdict (REAL / FAKE). An AI with live Google Search judges the content; offline fallback uses claim evidence and source reputation |
| Supporting signals | Writing-style model (Logistic Regression + TF-IDF on ISOT), VADER sentiment, source check |

### Datasets
| Purpose | Dataset |
|---|---|
| NLI verifier (pre-trained) | MNLI, FEVER-NLI, ANLI |
| Writing-style helper (trained here) | ISOT "Fake and Real News" (Kaggle) |
| Evaluating the full pipeline | LIAR (labelled political claims) via `scripts/prepare_liar.py` |

### Limitations (be honest in your viva)
- No automatic system can *prove* truth. Evidence may be missing, outdated, or itself wrong. When evidence is thin the result shows a lower confidence level.
- Very new or very local events may not be covered by any source yet.
- NLI models can make mistakes with complex sentences, numbers and negation. The evidence is shown so a human can check it.
- Photos: only text inside the image is verified. Edited, AI-generated or out-of-context photos need reverse-image search or forensic tools (future work).
- Videos: only the spoken words (transcript) are verified, not the pictures.

### Future work
Reverse-image search and image forensics, deepfake detection, multilingual claims, retrieval of full articles instead of snippets, fine-tuning NLI on a domain-specific claim dataset.

### Team
*Add your name, roll number, guide and institute here.*
""")
