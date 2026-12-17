# Sprachliche Robustheit von Vision-Language-Modellen im Map VQA

Ein Reproduzierbarkeitsexperiment, das zwei bestehende Vision-Language-Modelle (Qwen2.5-VL-7B-Instruct und InternVL3-8B) auf einer Teilmenge von MapVerse auf Antwortstabilität und fachliche Korrektheit unter sprachlichen Perturbationen testet.  
Die Modelle, Pipeline, Ergebnisablage, optionale MLflow-Anbindung und Pilot-Werkzeuge sind lokal implementiert.  
GPU-Kompatibilität, tatsächliche Laufzeiten und die finale Kalibrierung müssen auf dem Server nachgewiesen werden.

Für den normalen Arbeitsablauf sind keine Container nötig.  
Tests verwenden Mocks beziehungsweise Fake-Adapter; nur ausdrücklich gestartete GPU-Kommandos laden Modellgewichte. `max_new_tokens=1024` bleibt bis zur realen Kalibrierung **provisorisch**.

## Ziel

Untersucht werden zwei bestehende Vision-Language-Modelle (VLMs) auf einer
Teilmenge von MapVerse. Bei unveränderten Karten werden Originalfragen mit
sprachlich veränderten Varianten verglichen. Antwortstabilität und fachliche
Korrektheit werden getrennt bewertet.

## Forschungsfragen

| ID | Forschungsfrage | Erforderliches Ergebnis |
| --- | --- | --- |
| FF1 | Wie stabil bleiben Antworten unter bedeutungserhaltenden Paraphrasen und leichtem Zeichenrauschen? | Invarianz-Rate je Perturbationstyp und Modell sowie gepaarter Vergleich beider Raten. |
| FF2 | Wie häufig passen Modelle ihre Antworten bei der Umkehr räumlicher Beziehungen korrekt an? | Äquivarianz-Rate und zusätzlicher Anteil der Inversionspaare mit zwei korrekten Antworten. |
| FF3 | Wie verteilen sich Invarianz- und Äquivarianzfehler? | Fehlerraten und Fallzahlen nach Kartentyp, Reasoning-Klasse und Legendenbezug. |
| FF4 | Wie hängt Paraphrasenstabilität mit der Korrektheit der Originalantwort zusammen? | Vergleich der Original-Accuracy zwischen stabiler und instabiler Paraphrasengruppe samt Fallzahlen. |

Die im Anhang der Vorlage erwartete positive Beziehung zwischen Stabilität und
Korrektheit ist eine **Forschungserwartung, kein Abnahmekriterium**. Es gibt
keine vorgegebene Mindest-Accuracy oder Mindestrobustheit der Modelle.

## Dokumentation

Die Dokumentation ist in vier Bereiche gegliedert. Sie beantworten
unterschiedliche Fragen und verweisen aufeinander.

### Quick Overview
| Einstieg | Inhalt |
| --- | --- |
| [Setup und Validierung](setup/README.md) | Lokale Installation, Tests und noch ausstehende GPU-Prüfungen |
| [Anforderungen](requirements/README.md) | Forschungsdesign und verbindliche Abnahmekriterien |
| [Entscheidungen](decisions/README.md) | ADR Index aller getroffenen Entscheidungen |
| [Pipeline und Ergebnisse](components/pipeline/README.md) | CLI, Dateiformate, Kalibrierungs- und Laufzeitpilot |
| [Komponenten](components/README.md) | Implementierungsstatus und Architektur |
| [Komponente: Data Loader](components/data-loader/README.md) | CSV-Schemata, Beziehungen und Bildpfade |
| [Komponente: Model Adapter](components/models/README.md) | Konfiguration, gemeinsame Schnittstelle und Adapter |
| [Tool: MLflow](components/mlflow/README.md) | Lokaler Server, SSH, Slurm, UI und Wiederherstellung |
| [Tool: Potato](components/variant-validation/README.md) | Question Variant Reviewing Tool |
| [Contribution](CONTRIBUTION.md) | Branch-, Commit- und PR-Konventionen |
| [Zensical](zensical.md) | Dokumentation pflegen und bauen |

### [Anforderungen](requirements/README.md) - *was muss das Projekt am Ende erfüllen?*

ID-Schema, Domänenlandkarte, Mapping Anforderung → Komponente

- [Datenauswahl](requirements/data.md) - DAT-01 bis DAT-05
- [Sprachliche Perturbationen](requirements/perturbations.md) - PER-01 bis PER-08
- [Modelle & Inferenz](requirements/inference.md) - MOD-01 bis MOD-07
- [Antwortverarbeitung](requirements/answer-processing.md) - ANT-01 bis ANT-07
- [Evaluationsmetriken](requirements/metrics.md) - MET-01 bis MET-06
- [Statistik](requirements/statistics.md) - STA-01 bis STA-05

### [Entscheidungen](decisions/README.md) - *wie werden Anforderungen in Umsetzung übersetzt?*

Vollständiger Index aller ADRs (Architecture Decision Records), sortiert nach Status:  

- **Proposed**  in Diskussion, noch nicht verbindlich
- **Accepted** - entschieden, verbindlich
- **Rejected** - erwogen und verworfen, bleibt dokumentiert

Jedes ADR dokumentiert *eine* Entscheidung mit Kontext, Alternativen,
Begründung und Konsequenzen. Ein ADR, das eine Anforderung löst, verlinkt
diese; die Domänenseite verlinkt zurück. Die Anforderungen bleiben die
Quelle der Wahrheit - das ADR beschreibt nur, *wie* sie erfüllt werden.

### [Komponenten](components/README.md) - *was wird gebaut?*
Architekturdiagramm und Mapping Anforderung → Komponente  
Implementierte Komponenten:

- **[Data Loader](components/data-loader/README.md)**
    - [CSV Loading](components/data-loader/csv-loading.md)
    - [Original Question Schema](components/data-loader/original-question-schema.md)
    - [Question Variants Schema](components/data-loader/question-variant-schema.md)

### [Abnahme & offene Punkte](requirements/acceptance.md) - *was ist der Status?*

- Checkliste zur Abnahme, verweist für offene Entscheidungen auf den [ADR-Index](decisions/README.md)

### Drei Lesepfade

Die Dokumentation ist an drei Achsen organisiert, die aufeinander verweisen.
Wähle den Einstieg, der zu deiner aktuellen Frage passt.

**„Was muss gebaut werden?"** - Du arbeitest an einer Komponente:

1. [Komponenten - Übersicht](components/README.md) - Mapping-Tabelle
   Anforderung → Komponente
2. Komponentenseite (z. B. [Data Loader](components/data-loader/README.md))
   inkl. Abschnitt *Related decisions*
3. Verlinkte Anforderungsseite (z. B. [Datenauswahl](requirements/data.md))
4. Verlinkte ADRs (z. B. [ADR-0002](decisions/adr-0002-data-loader.md))

**„Welche Anforderung gilt für X?"** - Du prüfst die Vollständigkeit:

1. [Anforderungen - Übersicht](requirements/README.md) - Domäne wählen
2. Anforderungsseite - Anforderungstext und Abnahmekriterium lesen
3. *Umgesetzt von* → verantwortliche Komponente
4. *Entscheidungen* → verlinkte ADRs (falls vorhanden)
5. [Abnahme & offene Punkte](requirements/acceptance.md) - Gesamtstatus

**„Warum ist X so entschieden?"** - Du prüfst eine Design-Entscheidung:

1. [Decision Records - Übersicht](decisions/README.md) - ADR suchen
2. ADR lesen (Kontext, Optionen, Entscheidung, Konsequenzen)
3. *Löst Anforderungen* → betroffene Domänenseite
4. *Verwandt* → betroffene Komponentenseite

Die **Anforderungen** sind die *Quelle der Wahrheit*: eine Anforderung steht
genau einmal, auf genau einer Domänenseite. **ADRs** dokumentieren
Entscheidungen; jede Entscheidung steht in genau einer ADR-Datei.
**Komponentenseiten** verweisen auf Anforderungen und ADRs, sie wiederholen
sie nicht.


## Konventionen

- **[Contribution](CONTRIBUTION.md)** - Branch-Konventionen, Commit-Format,
  Review-Prozess
- **[Zensical Quick Guide](zensical.md)** - Dokumentation bearbeiten und
  veröffentlichen

