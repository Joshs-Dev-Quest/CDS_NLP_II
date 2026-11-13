# Gepaarte Hypothesentests

`nlp_project.evaluation.statistics.evaluate_hypotheses` implementiert die
[Statistikanforderungen STA-01–05](../../requirements/statistics.md) als reine
Python-Berechnung ohne zusätzliche Abhängigkeiten. Die Funktion startet keine
Modelle, benötigt keine GPU und greift nicht auf Dateien oder MLflow zu.
Die vorhandene Metrikauswertung bindet diese Funktion automatisch ein. Sie läuft
nach der Inferenz, beim Nachholen und bei `make evaluate RUN_ID=...` oder
`RUN_DIR=...`; `make evaluate-local` berechnet die gleichen Berichte offline.

## Konfiguration und Aufruf

```toml
[evaluation]
enabled = true

[evaluation.statistics]
enabled = true
seed = 42
```

Die Statistik ist standardmäßig aktiviert. Beide Verfahren verwenden weiterhin
fest 10.000 Wiederholungen. `enabled = false` unter `evaluation.statistics`
deaktiviert nur die Hypothesentests; die übrigen Metriken werden berechnet.
`evaluation.enabled = false` deaktiviert die gesamte **automatische** Evaluation.
Ein expliziter manueller Evaluationsaufruf führt die Auswertung trotzdem aus.

```bash
make evaluate RUN_ID=<run-id> CONFIG=/path/to/config.toml
make evaluate-local RUN_DIR=/path/to/run CONFIG=/path/to/config.toml
```

Bei neuen Runs werden Statistikaktivierung und Seed vor der Inferenz in der
checksummengeschützten `configuration.json` gesichert. Automatische Evaluation
und `make resume-workflow` verwenden diese gespeicherten Werte auch dann, wenn
die aktuelle TOML inzwischen geändert wurde. Für die **manuelle Neuauswertung**
gilt pro Einstellung:

1. Explizites Python-CLI-Argument `--statistics` / `--no-statistics` bzw. `--statistics-seed`.
2. Die gewählte Workflow-Config einschließlich ihrer Standardwerte.
3. Gespeicherte Einstellungen des Runs, wenn keine Config/kein Override gewählt wurde.
4. Für alte Runs ohne Statistiksettings: aktiviert, Seed 42.

```bash
uv run --locked --group tracking python scripts/evaluate_metrics.py \
  --workflow-config configs/workflow.toml --run-id <run-id> --log-mlflow \
  --statistics --statistics-seed 73
```

Make verwendet die mit `CONFIG` gewählte Datei. Es gibt keine zusätzlichen
Statistik-Umgebungsvariablen. Bei `RUN_ID` werden weiterhin nur die archivierten
Daten heruntergeladen; ein anderer Seed benötigt weder neue Inferenz noch
Scratch-Zugriff. Unbekannte Statistikschlüssel, nichtboolesche Schalter und
negative/nichtganzzahlige Seeds werden mit einem Konfigurationsfehler abgelehnt.

## Eingaben und Paarung

Die Funktion erhält:

- `groups`: die Datensätze aus `groups.jsonl` der bestehenden Metrikauswertung.
  Für jede Originalfrage und jedes Modell werden die Bedingungen `paraphrase`
  und `noise` anhand der IDs gepaart, unabhängig von der Reihenfolge.
- `question_maps`: Zuordnung **aller erwarteten** Originalfragen zu `map_id`,
  aus derselben gesicherten Fragen-CSV, die für die Metriken verwendet wurde.
  Nicht nur die Fragen mit vorhandenen oder erfolgreichen Antworten übergeben.
- `model_ids`: die erwarteten ein oder zwei Modell-IDs; fehlende Gruppen eines
  Modells werden so auch bei vollständig fehlenden Ergebnissen erkannt.
- `execution_mode`: `main`, `pilot` oder `smoke` sowie `comparison_version`
  aus dem Metrikbericht, beispielsweise `structured-comparison-v2`.
- `seed`: nichtnegative ganze Zahl, standardmäßig **42**.

```python
from nlp_project.evaluation.statistics import evaluate_hypotheses

report = evaluate_hypotheses(
    groups=group_records,
    question_maps={q.question_id: q.map_id for q in questions},
    model_ids=[m["model_id"] for m in metric_report["models"]],
    execution_mode=metric_report["execution_mode"],
    comparison_version=metric_report["comparison"],
    seed=42,
)
```

`group_records`, `questions` und `metric_report` stammen aus derselben validierten
Evaluation. Die Statistik interpretiert die Antworten nicht erneut: Sie verwendet
`stable` und `complete` aus den bestehenden Stabilitätsgruppen. Inversionsgruppen
werden ignoriert. Die Verantwortung für Snapshot-Prüfung und spätere Speicherung
liegt beim aufrufenden Evaluationsworkflow.

## Festgelegtes Verfahren

Je Originalfrage ist die Differenz `d = stable_paraphrase - stable_noise`, also
−1, 0 oder +1. Die Effektgröße ist `sum(d) / Anzahl Originalfragen`, mit der
festen Richtung **Paraphrase minus Zeichenrauschen**. Jede Frage erhält dasselbe
Gewicht. Karten mit mehr Fragen tragen entsprechend mehr bei; es wird nicht der
ungewichtete Mittelwert der Kartenraten getestet.

Die Nullhypothese lautet `Δ = 0`, die Alternative `Δ ≠ 0`. Für den vorgegebenen
Permutationstest wird unter der Nullhypothese Austauschbarkeit der beiden
Bedingungen innerhalb ganzer Karten angenommen. Ein bloß gleicher Mittelwert
allein garantiert diese Annahme nicht. Karten werden als unabhängige Cluster
behandelt; die Abhängigkeiten der Fragen innerhalb einer Karte bleiben erhalten.

**Bootstrap:** Bei `K` Karten werden 10.000-mal jeweils `K` Karten gleichverteilt
mit Zurücklegen gezogen. Alle Fragen und beide Bedingungen einer gezogenen Karte
bleiben zusammen; mehrfach gezogene Karten zählen mehrfach. Die Differenz wird
mit der jeweiligen resample-spezifischen Anzahl Fragen neu berechnet. Das
95%-Perzentilintervall verwendet die Quantile 0,025 und 0,975, linear interpoliert
bei Position `(n - 1) × p` der sortierten Bootstrap-Werte.

**Permutation:** In 10.000 zufälligen Vertauschungen wird je Karte unabhängig
entschieden, ob die beiden Bedingungen **für sämtliche Fragen dieser Karte**
getauscht werden. Das entspricht einem gemeinsamen Vorzeichenwechsel ihrer
Differenzen. Extreme Ergebnisse erfüllen `abs(Δ_perm) >= abs(Δ_beobachtet)`;
Gleichstände zählen mit. Da der Nenner konstant ist, werden für diesen Vergleich
ganzzahlige Summen verwendet. Der Monte-Carlo-p-Wert ist `(extreme + 1) / 10001`,
auch bei kleinen Kartenanzahlen; es erfolgt kein Wechsel auf einen exakten Test.

Die [Bootstrap-Referenz](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
beschreibt Perzentilintervalle; die
[Permutationsreferenz](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
beschreibt gepaarte Vertauschungen und die konservative +1-Korrektur.
Hier wird explizit der Betrag der Differenz als zweiseitige Extremheitsregel
verwendet. SciPy ist keine Laufzeitabhängigkeit.

**Reproduzierbarkeit:** Lokale `random.Random`-Instanzen verwenden Seed 42 für
Bootstrap und 43 für Permutation (bei einem Override: `seed` und `seed + 1`).
Fragen, Karten und Modelle werden vor der Berechnung nach IDs sortiert. Die
Verfahren beeinflussen weder den globalen Zufallszustand noch einander. Jedes
Modell verwendet dieselben Seed-Werte, sodass eine Modellauswahl oder andere
Eingabereihenfolge seine Ergebnisse nicht verändert. Bitgenaue Reproduktion
setzt dieselbe Methodenversion und eine kompatible Python-Umgebung voraus.

**Bonferroni:** Die Testfamilie umfasst fest zwei Modelle, auch beim Auswerten nur
eines Modells. Berichtet werden der rohe p-Wert, `min(1, 2 × p)` und die
Entscheidung `p < 0,025`. Das 95%-Intervall ist **nicht** für Mehrfachtests
korrigiert; die Signifikanzentscheidung wird ausschließlich aus dem p-Wert
abgeleitet. Pilot-Auswertungen sind als `exploratory` gekennzeichnet, Main als
`confirmatory`; das ersetzt nicht die Datenfreigabe und Modellkalibrierung.
Untergruppenanalysen sind nicht Bestandteil dieser Funktion.

## Ungeeignete oder ungültige Daten

| Fall | Ergebnis |
| --- | --- |
| Smoke-Run | `not_applicable`, Grund `smoke_run` |
| Keine erwarteten Fragen | `not_applicable`, Grund `no_questions` |
| Weniger als zwei Karten mit gepaarten Fragen | `not_applicable`, Grund `fewer_than_two_maps` |
| Fehlende Paraphrasen-/Rauschgruppe einer erwarteten Frage | `not_applicable`, Grund `unpaired_questions`; kein Ausschluss der Frage |
| Unvollständiges Variantendesign (`complete=false`) | `not_applicable`, Grund `incomplete_variant_groups`; kein Test auf einer gefilterten Teilmenge |
| Fehlende/fehlerhafte Modellantwort bei vollständigem Variantendesign | Das vorhandene `stable=false` bleibt als Misserfolg im Nenner |
| Alle Differenzen null | Gültiges Ergebnis: Effekt 0, Intervall [0, 0], p = 1 |
| Doppelte Gruppen, unbekannte IDs/Bedingungen, falsche Typen oder `stable=true` bei `complete=false` | Verständlicher `ValueError`, kein scheinbar nichtsignifikantes Ergebnis |

Gründe können gemeinsam auftreten. Bei `not_applicable` sind Intervall, p-Werte,
Signifikanzentscheidung und Anzahl extremer Permutationen `null`. Deskriptive
Raten und Differenz bleiben nur bei vollständiger Paarung außerhalb von Smoke
verfügbar. Bereits wenige Karten erlauben zwar die Berechnung, liefern aber
nur grobe Permutationsauflösung und möglicherweise instabile oder degenerierte
Bootstrap-Intervalle. Ein Intervall [1, 1] bei wenigen Karten bedeutet daher
nicht automatisch einen signifikanten Test. Fallzahlen müssen mitberichtet werden.

## Ergebnisformat

Das Ergebnis ist vollständig JSON-serialisierbar (auch mit `allow_nan=False`):

- `schema_version=1`, `method_version=paired-map-invariance-v1`, Vergleichsversion,
  Modus, Analyseart, Kontrast, Testverfahren, 10.000 Wiederholungen, beide Seeds,
  RNG-Bezeichnung, Testfamilie und Alpha dokumentieren die Berechnung.
- `pairs` enthält die kanonisch sortierten Modell-/Frage-/Karten-Zuordnungen samt
  gepaarten Stabilitäts- und Vollständigkeitswerten; fehlende Bedingungen sind `null`.
- `statistics_sha256` identifiziert diese normalisierten Eingaben und die
  Methodeneinstellungen. Er ist kein Ersatz für die Prüfsummen der Quelldateien.
- `models` enthält je Modell Status/Gründe, erwartete und gepaarte Fragenanzahl,
  ungepaarte/unvollständige Fragenanzahl, Kartenanzahl **der gepaarten Fragen**,
  beide Raten, Differenz, Intervall, p-Werte, Signifikanz und Extremzählung.

Es gibt keine Uhrzeit oder Dateipfade im Bericht. Identische normalisierte
Eingaben und Einstellungen erzeugen identische Berichte. Eine geänderte
Vergleichsversion, Seed oder Karten-/Fragenzuordnung verändert die Identität.

## Prüfung

`tests/test_evaluation_statistics.py` prüft analytisch bekannte und vollständig
aufzählbare kleine Beispiele, ungleiche Kartengrößen, gemeinsame Vertauschungen
innerhalb einer Karte, Richtungstausch, Gleichstände, Bonferroni und die
+1-Korrektur. Weitere Fälle prüfen Reihenfolge/Modellauswahl, Seeds, unveränderte
Eingaben, JSON-Format, unvollständige Designs und die Kompatibilität mit den
Ausgabedaten der tatsächlichen Metrikauswertung. Alle Modelle dabei sind Fakes.


## Berichte und MLflow

Die lokale Auswertung schreibt unter `evaluation/metrics/<evaluation-sha256>/`
zusätzlich `statistics.json` und einen eigenständigen `statistics.html`-Bericht.
Beide werden zusammen mit den bisherigen Metrikdateien als **Parent-Artefakte**
veröffentlicht. JSON enthält die vollständigen Paare, Verfahren, Gründe,
Einstellungen und Prüfsummen der verwendeten CSVs/Ergebnisse. HTML bietet eine
Tabelle mit Effekt, Intervall, p-Werten, Entscheidung, Fallzahlen und Status.

Die Evaluationsidentität berücksichtigt auch die Statistiksettings,
Methodenversion und normalisierten statistischen Eingaben. Andere Seeds oder
deaktivierte Statistik erhalten eigene Verzeichnisse; vorhandene Berichte werden
nicht durch eine andere Einstellung ersetzt. Identische Einstellungen und Daten
liefern identische Statistikberichte. Der separate `statistics_sha256` bezeichnet
die statistischen Eingaben, der `evaluation_sha256` zusätzlich die konkrete
Metrikauswertung und deren Quelldateien.

An den **bestehenden Modell-Child-Runs** stehen:

| MLflow-Metrik | Bedeutung |
| --- | --- |
| `stats_invariance_difference` | Paraphrase minus Zeichenrauschen |
| `stats_ci95_lower`, `stats_ci95_upper` | Unkorrigiertes 95%-Cluster-Bootstrap-Intervall |
| `stats_p_value`, `stats_p_value_bonferroni` | Roher und für zwei Modelle korrigierter p-Wert |
| `stats_significant` | 1 bei `p < 0,025`, sonst 0; undefiniert bei nicht auswertbaren/deaktivierten Tests |
| `stats_question_count`, `stats_paired_question_count`, `stats_map_count` | Datengrundlage |
| `stats_unpaired_question_count`, `stats_incomplete_question_count` | Fehlende Paarungen bzw. unvollständiges Variantendesign |

Tags `metrics_statistics_status`, `metrics_statistics_reasons`,
`metrics_statistics_method`, `metrics_statistics_analysis_role`,
`metrics_statistics_seed` und `metrics_statistics_sha256` identifizieren die
zuletzt veröffentlichte Analyse. Das bisherige `metrics_evaluation_sha256`
verweist auf ihren vollständigen Berichtspfad. Keine dieser Angaben wird als
unveränderlicher Inferenzparameter geschrieben.

Nicht definierte Zahlen erscheinen lokal als `null`, in MLflow als `NaN`.
So bleiben bei einer später deaktivierten oder ungeeigneten Auswertung keine
alten p-Werte als aktuelle Werte stehen. Die `stats_*`-Metriken erhalten den
**Veröffentlichungszeitpunkt**, auch wenn eine ältere gecachte Analyse erneut
gewählt wird; ihre historischen Werte bleiben in MLflow erhalten. Die Berichte
selbst bleiben reproduzierbar. Für Status und Gründe immer auch die Tags lesen.

`not_applicable` ist ein dokumentiertes Ergebnis, kein Berechnungsfehler; die
übrige Evaluation darf damit erfolgreich abschließen. Eine Exception während
der Berechnung lässt die Evaluation fehlschlagen. Ein Uploadfehler lässt die
Veröffentlichung fehlschlagen; lokale Berichte und Inferenzdaten bleiben erhalten.
`resume-workflow` holt den automatischen Ablauf nach. Bei Run-ID-Neuauswertung
wird derselbe Evaluationsbefehl wiederholt. Basisartefakte und ursprünglicher
Workflow-/Inferenzstatus werden durch Run-ID-Auswertungen nicht verändert.

Der lokale MLflow-Integrationstest prüft automatische Veröffentlichung,
Neuauswertung ohne Quelldateien, Seed-Wechsel, Deaktivierung und Rückkehr zu einer
älteren Analyse einschließlich JSON-/HTML-Download und unveränderter Basis-Runs.
Es werden Fake-Modelle und ein temporärer lokaler Server verwendet.
