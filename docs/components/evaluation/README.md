# Evaluation

Die Evaluation berechnet Metriken aus bereits gespeicherten Inferenz-Ergebnissen.
Sie startet kein Modell und benötigt weder GPU noch Bilder.

| Metrik | Status | Anleitung |
| --- | --- | --- |
| `original_accuracy` | implementiert als normalisierter Exact Match | [Original Accuracy](original-accuracy.md) |

[Robustheit und Formatmetriken](metrics.md) ergänzt Paraphrasen- und
Rausch-Invarianz, Inversions-Äquivarianz, paarweise Korrektheit, bedingte
Original-Accuracy sowie Listen- und Rankingmetriken. Der gemeinsame Einstieg
ist `make evaluate RUN_DIR=...`.

Vergleichsregeln und Nenner sind versioniert dokumentiert. Semantische Bewertung,
verblindete Adjudikation, Fehlerverteilungen nach Untergruppen und statistische
Konfidenzintervalle sind weitere Arbeitsschritte.
