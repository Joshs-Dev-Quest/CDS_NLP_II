# ADR-NNNN: Kurztitel der Entscheidung

> **TL;DR:** 
Das MapVerse Github Repository ist unter der MIT License veröffentlicht, jedoch zählt diese Lizenz normalerweise für Code/Software und nicht Daten.
Wurde mit dem Dozenten abgesprochen, sollten die Authoren keine Antwort geben, können wir die Bilder verwenden, da die Authoren diese auch im GitHub Repo veröffentlicht haben.

- **Status:** Accepted
- **Datum:** 28.09.2026
- **Entscheider:innen:** @Jo @Mic @Al
- **Domäne:** data
- **Löst Anforderungen:** DAT-05
- **Blockierend:** ja 

## Kontext

Welche Situation erzwingt eine Entscheidung?   
Falls die Lizenzen der Bilder es nicht zulassen, dass wir diese verwenden, darf die Arbeit nicht publiziert werden ausser wir klären dies mit den Urhebern ab.

Welche Anforderungen motivieren sie?   
[DAT-05](../requirements/data.md)  


## Betrachtete Optionen

1. **Option A** — Datensatz verwenden.
      - *Vorteile:*  
         Datensatz enthält Fragen und Bilder. Ist wissenschaftlich fundiert. Es spricht dafür, da die Authoren an einer Konferenz präsentieren.
      - *Nachteile:*  
         Risiko das die Bilder nicht freigegeben sind, da die Quellen als "öffentlich zugänglich" angegeben sind.
2. **Option B** — Anderer Datensatz suchen.
   - *Vorteile:*  
      Sicherheit für Bildlizenzen
   - *Nachteile:*  
      Aufwändig und evtl. gibt es so einen Datensatz nicht
3. **Option C** — Bilder auf Lizenzen prüfen.
   - *Vorteile:*  
      Vorteile von A und bei unserer Prüfung werden nur Bilder verwendet, welche die Lizenz dies zulässt.
   - *Nachteile:*  
      Ist aufwändig. Könnte sein, das wir zu wenig Bilder haben, welche invertierte Fragen zulassen.

Wenn eine Option verworfen wurde, weil sie gegen eine Anforderung verstößt,
wird das hier vermerkt (z. B. „verworfen: verletzt DAT-02").

## Entscheidung

Wir wählen **Option A**, weil es aktuell den wenigsten Aufwand bringt.
Falls die Authoren von MapVerse eine negative Antwort geben, müssten Sie MapVerse von GitHub entfernen.
Dies ist unwahrscheinlich, da das Paper an einer Konferenz vorgestellt wird.

Falls dieser Fall doch eintritt werden wir uns für **Option C** entscheiden.

## Konsequenzen

**Positiv:** Was wird einfacher? Was ist jetzt möglich?  
Datensatz ist jetzt so verwendbar.

**Negativ:** Welche Nachteile nehmen wir bewusst in Kauf? Was wird schwerer?  
Risiko für spätere Änderung, das wir auf **Option C** umsteigen besteht.

**Risiken:** Was könnte schiefgehen? Unter welchen Bedingungen würden wir diese Entscheidung überdenken?  
Die Bilder können nicht verwendet werden und die einzelnen Lizenzen müssen nachgeprüft werden.

## Verwandt

- Anforderungen: -
- Komponenten: -
- Ersetzt: -
- Ersetzt durch: -
- Verwandte ADRs: -