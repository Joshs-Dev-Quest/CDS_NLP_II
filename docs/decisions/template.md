# ADR-NNNN: Kurztitel der Entscheidung

> **TL;DR:** Ein Satz, der die Entscheidung zusammenfasst. Wer nur diesen Satz liest, soll wissen, was gilt.

- **Status:** Proposed
- **Datum:** DD.MM.YYYY
- **Entscheider:innen:** @Jo, @Mi @Al
- **Domäne:** data | perturbations | inference | answer-processing | metrics | statistics | cross-cutting
- **Löst Anforderungen:** DAT-01, DAT-02
- **Blockierend:** ja | nein

## Kontext

Welche Situation erzwingt eine Entscheidung?  


Welche Anforderungen motivieren sie?  


Welche Randbedingungen gelten (Zeitrahmen, Team, Rechenressourcen, Vorlage)?  


Keine Lösung in diesem Abschnitt — nur das Problem.  

## Betrachtete Optionen

1. **Option A** — Kurzbeschreibung.
        - *Vorteile:*  
            …
        - *Nachteile:* 
            …
2. **Option B** — Kurzbeschreibung.
        - *Vorteile:*  
            …
        - *Nachteile:* 
            …
3. **Option C** — Kurzbeschreibung.
        - *Vorteile:*  
            …
        - *Nachteile:* 
            …

Wenn eine Option verworfen wurde, weil sie gegen eine Anforderung verstößt,
wird das hier vermerkt (z. B. „verworfen: verletzt DAT-02").

## Entscheidung

Wir wählen **Option B**, weil …

Konkrete Werte, Parameter, Dateinamen, Schwellen gehören in diesen Abschnitt.
Er muss eindeutig genug sein, dass jemand die Entscheidung ohne weitere
Rückfrage umsetzen oder prüfen kann. Beispiele:

- Seed: `42`
- Stratifizierung: 50 pro `MapType`, dann anteilig nach `ReasoningClass`
- Datei: `data/processed/original_questions.csv`

## Konsequenzen

**Positiv:** Was wird einfacher? Was ist jetzt möglich?  


**Negativ:** Welche Nachteile nehmen wir bewusst in Kauf? Was wird schwerer?  


**Risiken:** Was könnte schiefgehen? Unter welchen Bedingungen würden wir diese Entscheidung überdenken? (Dieser Punkt ist der wichtigste für die spätere Auditierung.)  


## Verwandt

- Anforderungen: DAT-01, DAT-02
- Komponenten: [Question Sampling](../components/variant-validation/README.md)
- Ersetzt: -
- Ersetzt durch: -
- Verwandte ADRs: ADR-0002