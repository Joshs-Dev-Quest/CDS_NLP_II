# Decision Records

Alle bedeutsamen Entscheidungen im Projekt werden als ADRs
(Architecture Decision Records) geführt. Jedes ADR steht in genau einer Datei.
Diese Seite ist der einzige vollständige Index aller ADRs.

## Status-Lebenszyklus

| Status | Bedeutung |
| --- | --- |
| **Proposed** | In Diskussion, noch nicht verbindlich |
| **Accepted** | Entschieden, verbindlich |
| **Rejected** | Erwogen und verworfen (bleibt dokumentiert) |
| **Superseded by ADR-NNNN** | Durch neueres ADR ersetzt |
| **Deprecated** | Nicht mehr anwendbar |

## Offene Entscheidungen (Proposed)

| ID | Titel | Domäne | Löst | Blockierend |
| --- | --- | --- | --- | --- |
| [ADR-0002](adr-0002-data-loader.md) | Data Loader: Validierungsumfang und Strenge | technical | DAT-03, PER-01, PER-08 | nein |

## Entschiedene Entscheidungen (Accepted)

| ID | Titel | Domäne | Löst | Datum |
| --- | --- | --- | --- | --- |
| [ADR-0001](adr-0001-image-licensing.md) | Bildlizenzen: Vorgehen und Fallback | data | DAT-05 | 02.11.2026 |

## Verworfene Entscheidungen (Rejected)

| ID | Titel | Verworfen, weil … | Datum |
| --- | --- | --- | --- |
| — | — | — | — |

## Backlog — geplante ADRs (noch nicht erstellt)

Entscheidungen, die noch als ADR dokumentiert werden müssen. **Keine
Nummern und keine Dateilinks**, bis die Datei tatsächlich existiert — die
Nummer wird beim Anlegen vergeben. Die Liste entspricht den offenen
Festlegungen aus Abschnitt 9 der Vorlage, ergänzt um Entscheidungen, die
durch die bestehende Implementierung bereits getroffen, aber noch nicht
dokumentiert sind.

### Aus Abschnitt 9 der Vorlage (Forschungsdesign)

| Thema | Domäne | Löst |
| --- | --- | --- |
| Stichprobenziehung (MapVerse-Version, Methode, Seed, `Other`-Handling) | data | DAT-01, DAT-02 |
| Legendenannotation (Kriterien) | data | DAT-03 |
| Inversions-Eignung und `n_inv` | perturbations | PER-05, PER-06 |
| Zeichenrauschen (Positionen, geschützte Bestandteile) | perturbations | PER-03, PER-04 |
| Modellkonfiguration (Revisionen, Prompt, Ausgabelänge) | inference | MOD-02, MOD-04 |
| Normalisierung und Parsing (Äquivalenzklassen, Erkennung) | answer-processing | ANT-01, ANT-03–05 |
| MapVerse-Metriken (genaue Umsetzung) | metrics | MET-02 |
| Verblindete Prüfung (verborgene Info, Konfliktlösung) | answer-processing | ANT-06 |
| Leere Gruppen (`n_inv = 0`, leere Untergruppen) | metrics | MET-04–06 |
| Statistik (Seeds, Implementierung) | statistics | STA-02, STA-03 |
| Ablagestruktur (Dateiformate, Verzeichnisse) | cross-cutting | — |

### Rückwirkend zu dokumentieren (bereits implementiert)

Entscheidungen, die in `src/nlp_project/data/` bereits getroffen und gelebt
werden. Sie werden als **Accepted** dokumentiert, sobald das jeweilige ADR
geschrieben ist; bis dahin stehen sie hier, damit sie nicht vergessen werden.

| Thema | Gehört zu |
| --- | --- |
| Schema-Strenge: `frozen`, `kw_only`, `StrEnum`, keine Koerzierung | ADR-0002 (Data Loader) |
| CSV-Format: Enums als Werte, keine Aliase, `frozenset` für Reasoning-Klassen | ADR-0002 (Data Loader) |
| Bildpfad-Auflösung: Symlinks innerhalb `image_dir` erlaubt, keine Fallbacks | ADR-0002 (Data Loader) |
| `Positional` → `Spatial` wird **nicht** automatisch gemappt | ADR-0002 (Data Loader) + ADR-0003 (Sampling, geplant) |
| Loader erzwingt keine Forschungsanforderungen | ADR-0002 (Data Loader) |

## So entsteht ein neues ADR

1. Kopiere `template.md` zu `adr-NNNN-kurztitel.md`. NNNN ist die nächste
   freie Nummer. Nummern werden monoton vergeben und nie wiederverwendet.
2. Fülle Kontext, Optionen, Entscheidung und Konsequenzen aus.
3. Setze den Status auf `Proposed`.
4. Trage das ADR in die Tabelle *Offene Entscheidungen* ein und entferne
   den zugehörigen Eintrag aus dem *Backlog*.
5. Öffne einen Pull Request zur Diskussion.
6. Bei Einigung: Status auf `Accepted`, Zeile in die Tabelle *Entschieden*
   verschieben.

## Konventionen

- **Nummern sind monoton und werden nie wiederverwendet.** Auch verworfene
  ADRs behalten ihre Nummer.
- **Verworfene Entscheidungen bleiben dokumentiert.** Sie verhindern, dass
  dieselbe Frage in drei Monaten erneut diskutiert wird.
- **Eine Accepted-Entscheidung wird nicht inhaltlich editiert.** Kleinere
  Klarstellungen (Tippfehler, Formatierung) sind erlaubt; inhaltliche
  Änderungen erfordern ein neues ADR mit `Ersetzt: ADR-NNNN`.
- **Ein ADR dokumentiert eine Entscheidung, keine Komponente.** Der Titel
  benennt die Entscheidung, nicht das Artefakt. Richtig: *„CSV-Format:
  Enums ohne Aliase"*. Falsch: *„CSV-Modul"*.
- **Jedes ADR, das eine Anforderung löst, verlinkt diese** im Feld
  *Löst Anforderungen*. Die zuständige Domänenseite verlinkt zurück.
- **Keine Backlog-Einträge in den ADR-Tabellen.** Wenn die Datei nicht
  existiert, hat der Eintrag in den Tabellen *Proposed*/*Accepted* nichts
  verloren.