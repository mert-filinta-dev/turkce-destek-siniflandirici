# Türkçe Destek Mesajı Sınıflandırıcı / Turkish Support Ticket Classifier

A dependency-free Python tool that sorts Turkish customer-support messages from a crypto exchange into categories and flags how urgent each one is.

> **Disclosure:** This project was built with AI assistance (Claude). I chose the problem from my own experience in crypto-exchange customer support, reviewed the code, and use it as a learning project for text classification.

## Why
In my year of Turkish/English support for a crypto exchange, the first minutes of every ticket went into the same two questions: *what is this about* and *how urgent is it*. This project automates that first triage step for Turkish text.

## What it does
- **Category** (6 classes): `para_yatirma` (deposit), `para_cekme` (withdrawal), `hesap_dogrulama` (KYC), `guvenlik` (security), `islem_ucret` (trading & fees), `p2p`
- **Urgency**: `high` / `medium` / `low` from keyword rules; money and account-access categories start one level higher
- **Probabilities** for the top 3 categories

## How it works
- **Turkish-aware preprocessing**: Turkish lowercasing (`I → ı`, `İ → i`), stopword removal, and a 5-character prefix as a lightweight stemmer for agglutinative words (*çekim, çekimim, çekimimi → çekim*)
- **Multinomial Naive Bayes** written from scratch with Laplace smoothing and log-probabilities (no scikit-learn)
- Model saved as readable JSON

## Usage
Requires Python 3.10+. No packages to install.

```bash
python cli.py train
python cli.py predict "Çekimim 6 saattir gelmedi"
python cli.py evaluate
python -m unittest -v
```

Example:
```
$ python cli.py predict "Telefonumu kaybettim Google Authenticator kodlarına erişemiyorum"
Category: guvenlik
Urgency:  high
  guvenlik         93.8%
```

## Results
Stratified 80/20 split (seed 42) on 90 messages: **77.8% accuracy** (14/18). Most errors are between `para_cekme` and `p2p`/`guvenlik`, which share words like *para* and *hesap*. With so little data the number is only a rough indicator.

## Data
`data/messages.csv` contains **90 synthetic example messages** written for this project (15 per category). They are not real customer messages and contain no personal data.

## Next steps
- Collect more varied (still synthetic or properly anonymized) examples
- Compare with TF-IDF + logistic regression
- Replace prefix stemming with a real Turkish morphological analyzer (e.g. Zemberek)
- Small web or mobile front end for agents

## License
MIT
