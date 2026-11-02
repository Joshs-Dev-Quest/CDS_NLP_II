# Sprachliche Robustheit von Vision-Language-Modellen im Map VQA

Ein Reproduzierbarkeitsexperiment, das zwei bestehende Vision-Language-Modelle
(Qwen2.5-VL-7B-Instruct und InternVL3-8B) auf einer Teilmenge von MapVerse
auf Antwortstabilität und fachliche Korrektheit unter sprachlichen
Perturbationen testet.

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

Die Dokumentation ist in drei Bereiche gegliedert. Sie beantworten
unterschiedliche Fragen und verweisen aufeinander:

### Anforderungen — *was muss das Projekt am Ende erfüllen?*

- **[Anforderungen — Übersicht](requirements/00-requirements.md)** — ID-Schema, Domänenlandkarte, Mapping Anforderung → Komponente
     - [Datenauswahl](requirements/data.md) — DAT-01 bis DAT-05
     - [Sprachliche Perturbationen](requirements/perturbations.md) — PER-01 bis PER-08
     - [Modelle & Inferenz](requirements/inference.md) — MOD-01 bis MOD-07
     - [Antwortverarbeitung](requirements/answer-processing.md) — ANT-01 bis ANT-07
     - [Evaluationsmetriken](requirements/metrics.md) — MET-01 bis MET-06
     - [Statistik](requirements/statistics.md) — STA-01 bis STA-05
- **[Abnahme & offene Punkte](requirements/acceptance.md)** — Checkliste zur
  Abnahme und Index aller offenen Festlegungen aus Abschnitt 9 der Vorlage

### Komponenten — *was wird gebaut?*

- **[Komponenten — Übersicht](components.md)** — Architekturdiagramm und
  Mapping Anforderung → Komponente
- **[Data Loader](components/data-loader/00-data-loader.md)** — *implementiert*
    - [CSV Loading](components/data-loader/csv-loading.md)
    - [Original Question Schema](components/data-loader/original-question-schema.md)
    - [Question Variants Schema](components/data-loader/question-variant-schema.md)

### Mitarbeit

- **[Contribution](CONTRIBUTION.md)** — Branch-Konventionen, Commit-Format,
  Review-Prozess
- **[Zensical Quick Guide](zensical.md)** — Dokumentation bearbeiten und
  veröffentlichen

## Zwei Lesepfade

Die Dokumentation ist an zwei Achsen organisiert, die aufeinander verweisen.
Wähle den Einstieg, der zu deiner aktuellen Frage passt.

**„Was muss gebaut werden?"** — Du arbeitest an einer Komponente:

1. [Komponenten — Übersicht](components.md) — Mapping-Tabelle
   Anforderung → Komponente
2. Komponentenseite (z. B. [Data Loader](components/data-loader/00-data-loader.md))
3. Verlinkte Anforderungsseite (z. B. [Datenauswahl](requirements/data.md))

**„Welche Anforderung gilt für X?"** — Du prüfst die Vollständigkeit:

1. [Anforderungen — Übersicht](requirements/00-requirements.md) — Domäne wählen
2. Anforderungsseite — Anforderungstext und Abnahmekriterium lesen
3. „Umgesetzt von"-Abschnitt → verantwortliche Komponente
4. [Abnahme & offene Punkte](requirements/acceptance.md) — Gesamtstatus

Die **Anforderungen** sind die *Quelle der Wahrheit*: eine Anforderung steht
genau einmal, auf genau einer Domänenseite. **Komponentenseiten** verweisen auf
Anforderungen, sie wiederholen sie nicht.
