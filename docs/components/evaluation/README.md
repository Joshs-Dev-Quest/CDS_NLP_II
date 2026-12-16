# Evaluation

Die Evaluation berechnet Metriken aus bereits gespeicherten Inferenz-Ergebnissen.
Sie startet kein Modell und benötigt weder GPU noch Bilder.

`make sbatch-experiment` führt die lokale Evaluation standardmäßig direkt nach
der Inferenz aus und veröffentlicht anschließend Ergebnisse und Berichte in
MLflow. `[evaluation] enabled = false` deaktiviert diesen Schritt. Status und
Fehler der einzelnen Phasen stehen in `RUN_DIR/workflow.json`.
Mit `make resume-workflow RUN_DIR=...` werden Evaluation und Veröffentlichung
ohne erneute Inferenz nachgeholt.

| Metrik | Status | Anleitung |
| --- | --- | --- |
| `original_accuracy` | implementiert als normalisierter Exact Match | [Original Accuracy](original-accuracy.md) |

[Robustheit und Formatmetriken](metrics.md) ergänzt Paraphrasen- und
Rausch-Invarianz, Inversions-Äquivarianz, paarweise Korrektheit, bedingte
Original-Accuracy sowie Listen- und Rankingmetriken. Der gemeinsame Einstieg
ist `make evaluate RUN_DIR=...`.

Vergleichsregeln und Nenner sind versioniert dokumentiert. Semantische Bewertung,
verblindete Adjudikation und Fehlerverteilungen nach Untergruppen sind weitere
Arbeitsschritte. [Gepaarte Hypothesentests und Konfidenzintervalle](statistics.md)
laufen standardmäßig in derselben Auswertung und veröffentlichen Kennzahlen
sowie JSON-/HTML-Berichte in MLflow. `[evaluation.statistics]` steuert
Aktivierung und Seed.
