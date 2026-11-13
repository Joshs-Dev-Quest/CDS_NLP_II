# Gepaarte Hypothesentests

`nlp_project.evaluation.statistics.evaluate_hypotheses` implementiert die
[Statistikanforderungen STA-01–05](../../requirements/statistics.md) als reine
Python-Berechnung ohne zusätzliche Abhängigkeiten. Die Funktion startet keine
Modelle, benötigt keine GPU und greift nicht auf Dateien oder MLflow zu.
**Die Einbindung in `make evaluate`, die automatische Evaluation, die zentrale
Config und die MLflow-Veröffentlichung folgt im zweiten Implementierungsschritt.**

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
