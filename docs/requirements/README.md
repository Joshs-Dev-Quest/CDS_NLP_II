# Anforderungen — Übersicht

Diese Seite ist der Einstieg in die verbindlichen Anforderungen des Projekts.
Sie erklärt das ID-Schema, verlinkt die sechs Anforderungsdomänen und zeigt,
welche Komponente welche Anforderung umsetzt.

**Grundregel:** Eine Anforderung steht genau einmal, auf genau einer
Domänenseite, mit ihrem vollständigen Text und ihrem Abnahmekriterium.
Komponentenseiten verweisen *auf* Anforderungen, sie wiederholen sie nicht.
So bleibt jede Änderung an einer Anforderung an einer einzigen Stelle.

## ID-Schema

Anforderungen sind nach Domäne gruppiert. Die ID-Präfixe sind stabil und
werden nicht umnummeriert, auch wenn eine Anforderung später entfällt
(sie wird dann als *entfallen* markiert, nicht entfernt).

| Präfix | Domäne | Seite | Anzahl |
| --- | --- | --- | --- |
| DAT | Datengrundlage (Stichprobe, Annotation, Lizenz) | [Datenauswahl](data.md) | 5 |
| PER | Sprachliche Perturbationen (Paraphrasen, Rauschen, Inversionen) | [Perturbationen](perturbations.md) | 8 |
| MOD | Modelle und Inferenz (Modelle, Revisionen, Dekodierung) | [Modelle & Inferenz](inference.md) | 7 |
| ANT | Antwortverarbeitung (Normalisierung, Matching, Verblindung) | [Antwortverarbeitung](answer-processing.md) | 7 |
| MET | Evaluationsmetriken (Accuracy, Invarianz, Äquivarianz, Fehler) | [Metriken](metrics.md) | 6 |
| STA | Statistische Auswertung (Bootstrap, Permutation, Bonferroni) | [Statistik](statistics.md) | 5 |

**Gesamt: 38 verbindliche Anforderungen.**

## Was hier nicht steht

- **Forschungsfragen FF1–FF4** stehen im [Überblick](../index.md), nicht in
  den Anforderungen. Forschungsfragen beschreiben, *was wir lernen wollen*;
  Anforderungen beschreiben, *was gebaut werden muss*. Die Trennung ist
  bewusst: FFs sind nicht abnehmbar, Requirements sind es.
- **Die Abnahmeliste** (Abschnitt 8 der Vorlage) steht in
  [Abnahme & offene Punkte](acceptance.md). Sie ist eine Checkliste pro
  Projektmeilenstein, keine zusätzliche Anforderung.
- **Offene Festlegungen** (Abschnitt 9 der Vorlage) sind auf die jeweilige
  Domänenseite verteilt und werden in
  [Abnahme & offene Punkte](acceptance.md) als Index geführt.

## Aufbau jeder Domänenseite

Jede Anforderungsseite folgt demselben Aufbau:

1. **Anforderungstabelle** — ID, verbindliche Anforderung, Abnahmekriterium.
   Wörtlich aus der Vorlage übernommen, ohne inhaltliche Änderung.
2. **Offene Festlegungen** — die Punkte aus Abschnitt 9, die diese Domäne
   betreffen, mit aktuellem Status.
3. **Umgesetzt von** — Links auf die Komponentenseiten, die diese Domäne
   erfüllen.

## Mapping Anforderung → Komponente

Die Tabelle zeigt, welche Komponente die primäre Verantwortung für welche
Anforderung trägt. Eine Anforderung kann in mehreren Komponenten *strukturell*
unterstützt werden (z. B. `PER-01` durch das Schema *und* durch den Loader);
die Tabelle nennt jeweils den Ort, an dem die Anforderung tatsächlich geprüft
oder erzwungen wird.

| Komponente | Anforderungen |
| --- | --- |
| **Question Sampling** | DAT-01, DAT-02, DAT-04 |
| **Variant Generation** | DAT-03, PER-01 – PER-06, PER-08 |
| **Variant Validation** | PER-07 |
| **Data Loader** | PER-01, PER-08 (strukturell); DAT-03, DAT-04 (Schema-Validierung) |
| **Model Inference** | MOD-01 – MOD-07 |
| **Manual Adjudication** | ANT-06 |
| **Scoring** | ANT-01 – ANT-05, ANT-07, MET-01 – MET-04, MET-06 |
| **Statistics** | STA-01 – STA-05 |
| **Figures & Report** | MET-05, Abnahmeliste |
| **(keine Komponente)** | DAT-05 — Lizenzklärung, blockierender Gate vor Selection |

**Hinweis zu DAT-05:** Die Lizenzklärung ist keine Komponente, sondern ein
blockierender Vorgang. Sie muss vor „Question Sampling" abgeschlossen sein,
andernfalls ist die gesamte Stichprobe nicht verwendbar. Status und
Konsequenzen sind in [Datenauswahl § Offene Festlegungen](data.md#offene-entscheidungen)
und in [Abnahme & offene Punkte](acceptance.md) dokumentiert.

## Zwei Lesepfade

Die Dokumentation unterstützt zwei Blickwinkel auf dasselbe Projekt:

**„Was muss gebaut werden?"** — ausgehend von einer Komponente:

1. [Komponenten-Übersicht](../components/README.md) → Mapping-Tabelle
2. Komponentenseite (z. B. [Model Inference](../components/data-loader/README.md))
3. Verlinkte Anforderungsseite (z. B. [Modelle & Inferenz](inference.md))

**„Was muss am Ende wahr sein?"** — ausgehend von einer Anforderung:

1. Diese Seite → Domänenseite wählen
2. Anforderungsseite → Abnahmekriterium lesen
3. Über „Umgesetzt von" zur verantwortlichen Komponente springen

Beide Wege führen zum selben Ziel. Die Anforderungen sind die *Quelle der
Wahrheit*; die Komponenten sind die *Umsetzung*.

## Abnahme und offene Punkte

- **[Abnahme & offene Punkte](acceptance.md)** — die Abschlusscheckliste
  (Abschnitt 8 der Vorlage) mit Links auf die jeweils geprüfte Anforderung,
  sowie der Index aller offenen Festlegungen (Abschnitt 9 der Vorlage) mit
  Status.
- **Offene Festlegungen** — verteilt auf die Domänenseiten:
  - [Datenauswahl](data.md#offene-entscheidungen) — Stichprobenziehung, Bildlizenzen, Annotation
  - [Perturbationen](perturbations.md#offene-entscheidungen) — Zeichenrauschen, Inversions-Eignung
  - [Modelle & Inferenz](inference.md#offene-entscheidungen) — Revisionen, Prompt-Format, Ausgabelänge
  - [Antwortverarbeitung](answer-processing.md#offene-entscheidungen) — Normalisierung, Verblindung
  - [Metriken](metrics.md#offene-entscheidungen) — leere Gruppen
- **Festgelegt:** [Statistik](statistics.md#implementierungsfestlegungen) — Seeds, Verfahren und Workflow-/MLflow-Anbindung implementiert.

## Abgrenzung: was *keine* Anforderung ist

Die Vorlage schreibt ausdrücklich keine konkrete Benutzeroberfläche, Datenbank,
Experiment-Tracking-Plattform oder Deployment-Architektur vor. Solche
Entscheidungen sind technische Umsetzungsdetails und keine aus dem
Forschungsdesign abgeleiteten Anforderungen.

Konkret bedeutet das:

- **MLflow, Docker, GitHub Pages, PostgreSQL** sind Werkzeuge, die das Projekt
  *gewählt* hat, um Anforderungen wie Reproduzierbarkeit (MOD-02, MOD-07) und
  Nachvollziehbarkeit (ANT-02, Abschnitt 8) zu erfüllen. Sie sind keine
  Anforderungen an sich und dürfen nicht als solche in die Anforderungstabelle
  aufgenommen werden.
- **Konkrete Dateiformate** (CSV, JSONL) stehen in den Komponentenseiten, nicht
  in den Anforderungen. Die Anforderungen sagen *was* gespeichert werden muss
  (z. B. ANT-02: Rohantwort und normalisierte Antwort), nicht *wie*.
- **CI, Linting, Formatierung** sind Entwicklungsinfrastruktur und haben keine
  eigene Anforderung. Sie unterstützen die Einhaltung der Anforderungen, sind
  aber nicht Teil des Forschungsdesigns.

Wenn eine neue technische Entscheidung eine Anforderung berührt (z. B. „wir
speichern Rohantworten als JSONL"), wird die Anforderung selbst nicht geändert
— nur die Komponentenseite, die sie umsetzt.

## Warum jede Anforderung nur einmal steht

Eine Anforderung an zwei Orten zu pflegen führt zu Widersprüchen, sobald sie
sich ändert. Deshalb:

- **Domänenseiten** enthalten den verbindlichen Text und das Abnahmekriterium.
- **Komponentenseiten** enthalten eine kurze Zusammenfassung in einer
  „Requirements satisfied"-Tabelle plus einen Link auf die Domänenseite. Bei
  Abweichungen gilt immer die Domänenseite.
- **Diese Übersicht** enthält nur IDs, Titel und Verweise — keinen
  Anforderungstext.

Die Prüfung, ob eine Anforderung erfüllt ist, erfolgt über die Abnahmeliste in
[Abnahme & offene Punkte](acceptance.md) und, im laufenden Betrieb, über die
GitHub-Issues der jeweiligen Epics.