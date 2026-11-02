# Evaluationsmetriken


Alle Metriken MÜSSEN pro Modell ausgewertet werden. Stabilität und Korrektheit MÜSSEN getrennt bleiben: Eine konsistente Antwort kann falsch sein; eine passende Relationsumkehr beweist nicht, dass beide Antworten korrekt sind.

| ID | Metrik | Verbindliche Berechnung und Ausgabe |
| --- | --- | --- |
| MET-01 | Original-Accuracy | Anteil der 150 Originalfragen mit vollständig korrekter Originalantwort. |
| MET-02 | Formatbezogene Korrektheit | Ergänzend MapVerse-Metriken: Exact Match/Accuracy, Precision/Recall für Listen und Rank-wise Precision für Rankings. |
| MET-03 | Invarianz-Rate (FF1) | Getrennt für Paraphrasen und Zeichenrauschen: Anteil der Originalfragen, bei denen die Originalantwort und **alle drei** Variantenantworten nach den Vergleichsregeln übereinstimmen. Ein Erfolg erfordert die Übereinstimmung aller vier Antworten. |
| MET-04 | Äquivarianz-Rate (FF2) | Anteil der `n_inv` Inversionspaare, deren Antworten der vorab festgelegten Umkehr entsprechen. Zusätzlich separat den Anteil berichten, bei dem beide Antworten korrekt sind. |
| MET-05 | Fehlerverteilung (FF3) | Invarianz- und Äquivarianzfehlerraten nach Kartentyp, Reasoning-Klasse sowie mit/ohne Legendenbezug berichten; Fallzahlen je Gruppe angeben. Mehrfachzuordnungen zu Reasoning-Klassen bleiben erhalten. |
| MET-06 | Consistency-Conditioned Accuracy (FF4) | Anteil korrekter Originalantworten unter den Fragen mit stabilen Paraphrasen berechnen und mit dem entsprechenden Anteil der instabilen Gruppe vergleichen. Beide Gruppengrössen berichten. Ohne stabile Fälle ist die Accuracy der stabilen Gruppe nicht definiert. |

Für FF4 bezeichnet „stabil“ genau das strenge Paraphrasenkriterium aus MET-03. Die Korrektheit bezieht sich auf die Originalantwort, nicht auf einen Mittelwert über Variantenantworten.


# Offene Entscheidungen
| Thema | Offene Festlegung |
| --- | --- |
| Leere Gruppen | Darstellung und Behandlung von `n_inv = 0`, leeren Untergruppen und einer leeren instabilen Paraphrasengruppe; die leere stabile Gruppe ist bereits durch MET-06 geregelt. |
