
# Betrieb

Diese Seite beschreibt, wie der Review-Server gestartet, benutzt und
archiviert wird. Sie richtet sich an die Person, die den Review organisiert
(Admin) und an die beiden Reviewer:innen.

## Voraussetzungen

- `uv` ist installiert (siehe [Contribution](../../CONTRIBUTION.md))
- Das Repo ist ausgecheckt, `data/` enthält `original_questions.csv`
  und `variant_questions.csv`
- `tools/potato/config.yaml` ist vorhanden

## Admin: Vorbereitung

### 1. Merge-Datei erzeugen

Der Review-Server braucht eine kombinierte CSV mit Originalfrage und
Bild-URL pro Variante:

```bash
uv run python scripts/merging_orig_n_variant_csv.py \
  --questions data/original_questions.csv \
  --variants data/variant_questions.csv \
  --output data/review_combined.csv
```
