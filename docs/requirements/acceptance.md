# Abnahme und Ergebnisumfang


- [ ] Die Stichprobe erfüllt DAT-01 bis DAT-04 und enthält Karten-IDs, Frage-IDs, Kartentypen, Reasoning-Labels und manuell annotierten Legendenbezug.
- [ ] Der Antwortstatus der MapVerse-Autor:innen und das Vorgehen nach DAT-05 sind dokumentiert: bei negativer Antwort die Auswahl frei nutzbarer Karten aus dem Datensatz, bei ausbleibender Antwort die Projektannahme gemäss Dozentenabsprache.
- [ ] 450 Paraphrasen, 450 Rauschvarianten und `n_inv` Inversionen sind ihren Originalfragen zugeordnet und unabhängig durch zwei Teammitglieder bestätigt.
- [ ] Beide Modellrevisionen, die Dekodierungseinstellungen, die Kalibrierung der Ausgabelänge und die Laufzeitschätzung sind dokumentiert.
- [ ] Für beide Modelle sind alle vorgesehenen Eingaben erfasst; Rohantworten, normalisierte Antworten und fehlende Antworten sind nachvollziehbar.
- [ ] Nicht automatisch auswertbare Antworten wurden durch zwei Teammitglieder verblindet bewertet.
- [ ] Die Auswertung enthält alle Metriken aus Abschnitt 7 und beantwortet FF1 bis FF4 getrennt je Modell.
- [ ] Der Hauptvergleich enthält Ratendifferenz, 95%-Konfidenzintervall, p-Wert und Entscheidung unter der Bonferroni-Grenze.
- [ ] Untergruppenanalysen enthalten Fallzahlen und sind als explorativ gekennzeichnet.
- [ ] Die Ergebnisdarstellung benennt die Grenzen des Versuchs: nur ausgewählte Kartentypen und Modelle, nur eindeutig umkehrbare Relationen, mögliche Bedeutungsfehler in Paraphrasen sowie besondere Vergleichsregeln für Listen und Rankings.

# Offene Entscheidungen — Index

Alle zehn offenen Festlegungen aus Abschnitt 9 der Vorlage. Die
**verbindliche Formulierung** steht jeweils auf der verlinkten Domänenseite.
Diese Übersicht dient dem Projektstatus und dem Abgleich vor der Durchführung.

| # | Thema | Domänenseite | Status |
| --- | --- | --- | --- |
| 1 | Stichprobenziehung | [Datenauswahl](data.md#offene-entscheidungen) | offen |
| 2 | Bildlizenzen | [Datenauswahl](data.md#offene-entscheidungen) | offen, **blockierend** |
| 3a | Annotation — Legendenbezug | [Datenauswahl](data.md#offene-entscheidungen) | offen |
| 3b | Annotation — Inversion / `n_inv` | [Perturbationen](perturbations.md#offene-entscheidungen) | offen |
| 4 | Zeichenrauschen | [Perturbationen](perturbations.md#offene-entscheidungen) | offen |
| 5 | Modellkonfiguration | [Modelle & Inferenz](inference.md#offene-entscheidungen) | offen |
| 6a | Normalisierung und Parsing | [Antwortverarbeitung](answer-processing.md#offene-entscheidungen) | offen |
| 6b | MapVerse-Metriken | [Metriken](metrics.md#offene-entscheidungen) | offen |
| 7 | Verblindete Prüfung | [Antwortverarbeitung](answer-processing.md#offene-entscheidungen) | offen |
| 8 | Leere Gruppen | [Metriken](metrics.md#offene-entscheidungen) | offen |
| 9 | Statistik | [Statistik](statistics.md#implementierungsfestlegungen) | Verfahren, Seeds und Workflow-/MLflow-Anbindung implementiert; reale Studiendaten noch auszuwerten |
| 10 | Ablage | *(diese Seite — cross-cutting)* | offen |

## Ablage (cross-cutting)

Dateiformate und Ablagestruktur für Stichprobe, Varianten, Prüfprotokolle,
Modellergebnisse und Auswertung. Diese Festlegung betrifft **alle** Domänen
gleichzeitig und wird deshalb zentral hier geführt:

| Objekt | Vorschlag (zur Diskussion) | Betroffene Anforderungen |
| --- | --- | --- |
| Stichprobe | `data/processed/original_questions.csv` | DAT-01, DAT-04 |
| Varianten | `data/processed/question_variants.csv` | PER-02 – PER-08 |
| Prüfprotokolle | `data/processed/variant_reviews.csv` | PER-07 |
| Rohantworten | `results/{model}/{run_id}/raw_answers.jsonl` | MOD-03, MOD-05, ANT-02 |
| Normalisierte Antworten | `results/{model}/{run_id}/normalized_answers.jsonl` | ANT-01, ANT-02 |
| Metriken und Statistik | `results/{model}/{run_id}/metrics.json`, `stats.json` | MET-01 – MET-06, STA-01 – STA-05 |
| MLflow-Runs | extern, referenziert über `run_id` | MOD-02, MOD-07 |