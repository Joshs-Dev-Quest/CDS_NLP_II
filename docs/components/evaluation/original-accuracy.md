# Original Accuracy

Für alle Metriken mit strukturierter Listen-/Rankingbewertung verwende
[make evaluate](metrics.md). Diese Seite beschreibt die weiterhin verfügbare
Einzelauswertung v1.

`original_accuracy` ist der Anteil korrekter Originalantworten gegenüber der
Referenz, separat pro Modell:

```text
original_accuracy = korrekte Originalantworten / erwartete Originalfragen
```

Der Wert liegt zwischen 0 und 1. Beispielsweise entspricht `0.75` einer
Accuracy von 75 %. Varianten gehen nicht in diese Metrik ein.

## Bestehenden Run auswerten

Auf dem Server, im Repository-Verzeichnis, während MLflow mit `make mlflow`
läuft:

```bash
make original-accuracy RUN_DIR=runs/pilot-4089
```

Ersetze den Verzeichnisnamen durch deinen abgeschlossenen Run. Der Befehl
berechnet die Metrik aus `results.jsonl` und schreibt sie in die bestehenden
MLflow-Modell-Runs. Er führt keine Inferenz aus und braucht keinen Slurm-Job.
Falls der ursprüngliche Tracking-Upload fehlgeschlagen ist, werden dessen
Ergebnisse zuerst mit dem vorhandenen Recovery-Verfahren hochgeladen.

Nur lokal auswerten, ohne Verbindung zu MLflow:

```bash
make original-accuracy-local RUN_DIR=runs/pilot-4089
```

Neue Runs verwenden `RUN_DIR/inputs/original_questions.csv` nach erfolgreicher
Snapshot-Prüfung. Änderungen der Quelldatei beeinflussen die Auswertung nicht.
Für ältere Runs ohne Snapshot ist der Referenzpfad ausdrücklich anzugeben:

```bash
make original-accuracy RUN_DIR=runs/alter-run \
  QUESTIONS_CSV=/pfad/original_questions.csv
```

Direkte Python-Aufrufe verwenden `--questions-csv`. Verwende die ursprünglichen
vorbereiteten Originalfragen; `resolved_questions.csv` ist nicht dieses Format.
Bei vorhandenem Snapshot muss ein expliziter CSV-Pfad dessen Prüfsumme entsprechen.
Beschädigte Snapshots werden nicht durch aktuelle Quelldateien ersetzt.
`CONFIG=...` und `EXPERIMENT_TRACKING_URI` wählen weiterhin die MLflow-Verbindung.

## Vergleichsregel

Die Version `normalized-exact-match-v1` vergleicht die vollständige Antwort
mit der vollständigen Referenz nach folgender Normalisierung:

- Unicode-Normalisierung (NFKC), Kleinschreibung und Vereinheitlichung von
  Leerraum und Satzzeichen durch Tokenisierung.
- Bei Boolean-Antworten gelten `true` und `yes` beziehungsweise `false` und
  `no` als gleichwertig.
- Bei Counting-Antworten werden reine Zahlen kanonisiert: `4.00` entspricht
  `4`; Vorzeichen und Dezimalwerte bleiben bedeutungstragend.

Beispiel: ` SOUTHWEST! ` stimmt mit `Southwest` überein. Eine Antwort wie
`The answer is Southwest.` stimmt dagegen nicht überein. Es gibt bisher keine
Extraktion aus erklärendem Text, Alias-Tabelle oder semantische Bewertung.
Auch Listen werden als vollständige Zeichenfolgen verglichen; eine andere
Reihenfolge gilt derzeit als Abweichung. Diese erste Implementierung ersetzt
noch nicht die vollständige typabhängige Antwortverarbeitung aus den
[Anforderungen](../../requirements/answer-processing.md).

## Nenner und fehlende Antworten

Für `pilot` und `main` enthält der Nenner alle Originalfragen der übergebenen
CSV, für `smoke` nur deren erste Originalfrage. Es gibt keine feste Mindestzahl.
Fehlende Antworten, Fehler und nicht mehr ausgeführte Originalfragen eines
abgebrochenen Runs bleiben im Nenner und zählen als falsch. Die Auswertung
verlangt einen finalisierten Run; laufende Runs werden abgewiesen.

IDs, Fragetext, Karten-ID, Modellrevisionen und Ergebnisanzahlen werden gegen
die verfügbaren Metadaten geprüft. Referenzantworten sind in älteren Runs
nicht eingebettet: Bewahre die tatsächlich verwendete vorbereitete CSV auf.
Ihr SHA-256-Hash wird in der Auswertung gespeichert.

## Dateien und MLflow-Anzeige

Die Auswertung schreibt unterhalb des Run-Verzeichnisses:

```text
evaluation/original_accuracy/<evaluation-sha256>/
├── metrics.json      # Zusammenfassung pro Modell und Vergleichsversion
├── originals.jsonl   # Originalantwort, Referenz, Normalisierung und Treffer
└── tracking.json     # Upload-Status; nur bei angefordertem MLflow-Upload
```

Die ursprünglichen Inferenz-Ergebnisse bleiben erhalten. Der Hash berücksichtigt
Ergebnisdatei, Referenz-CSV, Modellrevisionen, Modus und Vergleichsversion.
Ein identischer erneuter Aufruf verwendet dieselben Auswertungsdateien und
MLflow-Run-IDs. Änderungen an Ergebnissen oder Referenzen erhalten einen anderen
Auswertungspfad. MLflow zeigt jeweils die zuletzt geloggte Auswertung an;
der Tag `original_accuracy_evaluation_sha256` verweist auf deren Artefakte.

Im MLflow-Experiment den Parent-Run aufklappen und einen Modell-Run öffnen.
Unter **Metrics** stehen:

| Name | Bedeutung |
| --- | --- |
| `original_accuracy` | Anteil korrekter Originalantworten, 0–1 |
| `original_count` | Erwartete Originalfragen, einschließlich fehlender Ergebnisse |
| `original_correct_count` | Korrekte Originalantworten |
| `original_missing_count` | Leere oder nicht vorhandene Antworten in Ergebniszeilen |
| `original_error_count` | Originalfragen mit Inferenzfehler |
| `original_unrecorded_count` | Originalfragen ohne Ergebniszeile, etwa nach Abbruch |

Die beiden Auswertungsdateien liegen zusätzlich als Artefakte am Parent-Run.
Der Status der Inferenz-Runs wird durch die Bewertung nicht geändert.

Bei Verbindungsfehlern bleiben die lokalen Auswertungen erhalten und der
Befehl meldet einen Fehlerstatus. Sobald MLflow wieder erreichbar ist, denselben
Make-Befehl wiederholen. Das erzeugt keine zusätzlichen Experiment-Runs.

## Tests

`make test` prüft die Berechnung mit Fake-Ergebnissen und MLflow-Mocks.
`make test-mlflow-integration` prüft zusätzlich den Upload, wiederholte
Auswertung und heruntergeladene Artefakte gegen einen temporären MLflow-Server.
Beide Wege benötigen weder Modellgewichte noch GPU.
