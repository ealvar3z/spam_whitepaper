# Enron Spam Bayes (Go Only)

One executable and three verbs:

- `download` -> fetch/extract Enron archives and build `enron_spam_data.csv`
- `train`    -> build paper-style Naive Bayes model (`bayes_model.tsv`)
- `score`    -> classify new text with `tf`, `bool`, or `legacy` variant

## Build

```bash
go build -o spamctl score.go
```

## 1) Download

```bash
./spamctl download --raw-dir raw_data --csv enron_spam_data.csv
```

Notes:
- Uses concurrent parsing workers to build CSV.
- Uses insecure TLS mode for this dataset host (certificate issues on source mirror).
- `--download-only` is available if you only want archives + extraction.

## 2) Train

```bash
./spamctl train --csv enron_spam_data.csv --model bayes_model.tsv
```

Paper-aligned training behavior:
- tokenization from Subject + Message
- drop features with document frequency `< 5` (`--min-doc-freq`)
- Information Gain ranking on Boolean presence
- keep top 3000 features (`--feature-count`)
- model stores both:
  - TF counts `Nt,c`
  - document counts `Mt,c`

Tuning knobs:
- `--min-token` (default `3`)
- `--min-doc-freq` (default `5`)
- `--feature-count` (default `3000`)
- `--workers` (default CPU count)

## 3) Score

From stdin:

```bash
echo "free viagra meds click now" | ./spamctl score --model bayes_model.tsv --variant tf --format pretty
```

Inline text:

```bash
./spamctl score --model bayes_model.tsv --text "meeting moved to 2pm" --variant bool --format json
```

Variants:
- `tf`     -> paper tf-nb (tf/idf + length normalization)
- `bool`   -> paper bool-nb
- `legacy` -> previous fallback scorer

Formats:
- `csv` (default)
- `pretty`
- `json`

