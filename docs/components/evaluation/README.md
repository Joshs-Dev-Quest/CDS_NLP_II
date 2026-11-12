# Evaluation

Die Evaluation berechnet Metriken aus bereits gespeicherten Inferenz-Ergebnissen.
Sie startet kein Modell und benötigt weder GPU noch Bilder.

| Metrik | Status | Anleitung |
| --- | --- | --- |
| `original_accuracy` | implementiert als normalisierter Exact Match | [Original Accuracy](original-accuracy.md) |

Weitere Robustheitsmetriken und die vollständige Antwortverarbeitung sind noch
nicht implementiert. Die aktuelle Vergleichsregel ist eine erste automatische
Auswertung, keine semantische Bewertung.
