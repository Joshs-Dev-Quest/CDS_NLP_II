# Robustheits- und Formatmetriken

## Ausführen

`make sbatch-experiment` berechnet diese Metriken standardmäßig nach der Inferenz
lokal und veröffentlicht sie anschließend in MLflow. Dies verwendet dieselbe
Funktion `evaluate_metrics` wie die separate Auswertung. In `configs/workflow.toml` kann
der automatische Schritt mit `[evaluation] enabled = false` deaktiviert werden.

Zur separaten Auswertung nach abgeschlossener Inferenz auf dem Server:

```bash
make evaluate RUN_DIR=runs/pilot-4090
```

Dieser Befehl wertet alle Metriken einschließlich `original_accuracy` aus und
loggt sie in die bestehenden MLflow-Child-Runs. MLflow muss erreichbar sein.
`make evaluate-local RUN_DIR=runs/pilot-4090` speichert nur lokal.
Referenzen und Varianten kommen bei neuen Runs aus den gesicherten Dateien unter
`RUN_DIR/inputs/`. Prüfsummen und Formatversion werden vor der Auswertung geprüft.
Änderungen an den ursprünglichen Quelldateien oder `paths.prepared_data` ändern
diese Evaluationsgrundlagen nicht. `CONFIG=...` wählt weiterhin die Verbindung
zu MLflow, ohne Referenzen aus dem aktuellen Datenverzeichnis zu übernehmen.
Bilder, Modellgewichte und GPU werden nicht benötigt.

Zur Neuberechnung auf dem eigenen Rechner genügt die MLflow-Run-ID:

```bash
make evaluate RUN_ID=<parent-oder-modell-run-id> CONFIG=configs/workflow.toml
```

`mlflow.tracking_uri` zeigt dabei auf den Server beziehungsweise SSH-Tunnel.
Benötigte Artefakte werden per MLflow in `paths.evaluation_cache` heruntergeladen
und lokal ausgewertet. Der Cache ist je Server und Parent-Run getrennt; eine
wiederholte Auswertung nutzt denselben Cache. Scratch-Zugriff ist nicht nötig.
Zurückgeschrieben werden nur Evaluationsmetriken, Evaluationstags und Berichte
unter `evaluation/metrics/...`. Inferenzartefakte, Run-Status und der ursprüngliche
Workflow-Status bleiben erhalten; es werden keine Basis-Runs erzeugt. Zum
Zurückschreiben sind entsprechende Rechte am MLflow-Dienst nötig.
`RUN_ID` und `RUN_DIR` dürfen nicht gleichzeitig gesetzt sein. Der direkte
Python-Aufruf verwendet `--run-id` anstelle von `--run-dir`.

Ältere Runs ohne Snapshot benötigen die ursprünglich verwendeten CSVs explizit:

```bash
make evaluate RUN_DIR=runs/alter-run \
  QUESTIONS_CSV=/pfad/original_questions.csv \
  VARIANTS_CSV=/pfad/question_variants.csv
```

Die Python-Flags heißen `--questions-csv` und `--variants-csv`. Bei Runs mit
Snapshot müssen explizit übergebene CSVs dessen Prüfsummen entsprechen; die
Auswertung verwendet weiterhin die gesicherten Dateien. Fehlende oder beschädigte
Snapshot-Dateien führen zu einem Fehler. Ohne Snapshot muss die ausführende
Person sicherstellen, dass die angegebenen CSVs tatsächlich zum Run gehören.

## Definitionen und Nenner

Alle Werte werden pro Modell berechnet. Fehlende, fehlerhafte oder nicht
aufgezeichnete Antworten zählen als Misserfolg, auch wenn alle Antworten fehlen.

| Metrik | Berechnung |
| --- | --- |
| `original_accuracy` | Vollständig korrekte Originale / alle erwarteten Originale |
| `paraphrase_invariance_rate` | Original und genau drei Paraphrasen sind nach Normalisierung identisch / alle Originale |
| `noise_invariance_rate` | Original und genau drei Rauschvarianten sind identisch / alle Originale; je eine deletion, duplication, transposition |
| `inverse_equivariance_rate` | Antwortpaare mit der festgelegten Relationsumkehr / alle vorbereiteten Inversionspaare |
| `inverse_both_correct_rate` | Paare mit zwei vollständig korrekten Antworten / alle vorbereiteten Inversionspaare |
| `stable_original_accuracy` | Korrekte Originale unter den stabilen Paraphrasengruppen / stabile Gruppen |
| `unstable_original_accuracy` | Korrekte Originale unter den übrigen Paraphrasengruppen / instabile Gruppen |
| `exact_match` | Vollständig korrekte Antworten / alle erwarteten Original- und Variantenantworten |
| `list_precision` | Mittelwert der Listen-Precision: Schnittmenge / vorhergesagte Menge |
| `list_recall` | Mittelwert des Listen-Recalls: Schnittmenge / Referenzmenge |
| `rank_wise_precision` | Mittelwert des Anteils exakt passender Ranggruppen an gleicher Position; Nenner je Antwort ist die größere Anzahl vorhergesagter und erwarteter Ranggruppen |

Formatmetriken werden über Antworten **makrogemittelt**, einschließlich
fehlender Ergebnisse (Wert 0). Listenmetriken betreffen nur `Listing`,
Rank-wise Precision nur `Ranking`. Zusätzliche oder fehlende Ranggruppen
verringern den Score. Eine falsche oder unvollständige Gleichstandsgruppe
zählt an ihrer Position als falsch. Diese explizite Regel ist die lokale
Operationalisierung; die genaue MapVerse-Referenzimplementierung und die
vollständige Parsing-Konvention sind in den Anforderungen noch offen.

Eine unvollständige Paraphrasen-/Rauschgruppe zählt als instabil und wird
zusätzlich über `*_incomplete_group_count` ausgewiesen. Es wird keine feste
Datensatzgröße verlangt. Smoke-Runs enthalten nur das erste Original;
Stabilitäts- und Inversionsraten sind dort nicht definiert.

Zu jeder Rate werden Fallzahlen gespeichert (`paraphrase_group_count`,
`noise_group_count`, `inverse_pair_count`, `stable_original_count`,
`unstable_original_count`, `*_count` bei Formatmetriken). Leere Gruppen erhalten
lokal `null` und in MLflow `NaN`, keine irreführende Null-Accuracy.

Die [Hypothesentests](statistics.md) vergleichen die beiden Invarianzraten
standardmäßig mit Bootstrap und Permutation auf Kartenebene. Aktivierung und
Seed werden über `[evaluation.statistics]` konfiguriert. Unvollständige Designs
oder Smoke-Runs werden ausdrücklich als nicht auswertbar berichtet.

## Vergleichsversion und Antwortformate

`structured-comparison-v2` verwendet die lexikalische Normalisierung der
[Original-Accuracy-Auswertung](original-accuracy.md#vergleichsregel).
Hinzu kommen:

- **Listen:** ungeordnete Mengen; Duplikate zählen einmal. Unterstützt werden
  JSON-Arrays sowie Komma, Semikolon, Zeilenumbruch und `and` als Trenner.
  Beispiel: `A, B` ist gleich `B and A`.
- **Rankings:** geordnete Ranggruppen; Gleichstände sind Mengen. Unterstützt
  werden JSON-Arrays mit geschachtelten Arrays für Gleichstände sowie `>`
  zwischen Ranggruppen und `=` zwischen Gleichständen. Komma, Semikolon und
  Zeilenumbruch können ebenfalls Ranggruppen trennen. Beispiel:
  `A = B > C` ist gleich `[["B", "A"], "C"]`. Wiederholte Entitäten in
  unterschiedlichen Rängen werden als nicht parsebar markiert.
- **Inversion:** Die vorbereitete Spalte `inverse_relation` wählt genau eine
  bidirektionale Regel: `north ↔ south`, `east ↔ west`, `above ↔ below` oder
  `left ↔ right`. Vollständige normalisierte Richtungsantworten werden
  verglichen; die Regel wird nicht aus den Referenzantworten abgeleitet.

Stabilität kann bei falschen Antworten hoch sein. Auch ein falsches Paar
`south → north` erfüllt `north_south`, selbst wenn die Referenzen
`north → south` lauten. `inverse_both_correct_rate` bleibt dann 0.

JSON-Arrays erlauben Namen mit Trennzeichen. Für freien Text gelten die
angegebenen Trenner wörtlich; mehrdeutige Namen, Prosa und nicht unterstützte
Formatierungen erfordern manuelle Prüfung. Es gibt keine semantische
Antwortextraktion. Erkannte Parsingfehler werden mit `needs_review` und
`review_count` markiert und bis zur Prüfung als falsch gewertet. Eine
verblindete manuelle Adjudikation wird hier nicht automatisiert.

Die ältere Einzelmetrik `make original-accuracy` behält ihre Vergleichsversion
v1. Für konsistente Listen-/Rankingbewertung und die neuen Metriken verwende
`make evaluate`: dessen Original-Accuracy verwendet dieselben strukturierten
Vergleiche wie alle übrigen Metriken.

## Ergebnisse und MLflow

Unter `RUN_DIR/evaluation/metrics/<sha256>/` liegen:

- `metrics.json`: Werte, Fallzahlen, Vergleichsversion und Eingabe-Hashes.
- `answers.jsonl`: alle erwarteten Antworten, Rohtext, normalisierte Antwort,
  Referenz, Einzelwerte und Prüfkennzeichnung.
- `groups.jsonl`: Stabilitätsgruppen und Inversionspaare mit Einzelergebnissen.
- `statistics.json` und `statistics.html`: Hypothesentests, Konfidenzintervalle, Status und nachvollziehbare Datengrundlage.
- `tracking.json`: Upload-Status, wenn MLflow aktiviert wurde.

Die fünf Auswertungsdateien werden am Parent-Run als Artefakte gespeichert.
Alle numerischen Metriken stehen an den Modell-Child-Runs. Die Tags
`metrics_comparison` und `metrics_evaluation_sha256` identifizieren die
Auswertung. Die Run-Hierarchie und Inferenzstatus bleiben erhalten.

Bei MLflow-Verbindungsfehlern bleiben die lokalen Ergebnisse erhalten. Den
Make-Befehl nach Wiederherstellung der Verbindung wiederholen; gespeicherte
Run-IDs werden wiederverwendet. Identische Eingaben erzeugen identische
Auswertungspfade und Zeitstempel. Geänderte Eingaben erhalten neue Artefaktpfade.

## Tests

`make test` prüft unter anderem konsistent falsche Antworten, strenge
Dreiergruppen, fehlende Ergebnisse, Inversionen, Listen, Rangfolgen und
Gleichstände mit Fake-Ergebnissen. `make test-mlflow-integration` prüft die
Übertragung gegen einen temporären MLflow-Server. Keine dieser Prüfungen lädt
Modellgewichte oder benötigt eine GPU.
