# Decision Records

Alle bedeutsamen Entscheidungen im Projekt werden als ADRs
(Architecture Decision Records) geführt. Jedes ADR steht in genau einer Datei.
Diese Seite ist der einzige vollständige Index.

## Status-Lebenszyklus

| Status | Bedeutung |
| --- | --- |
| **Proposed** | In Diskussion, noch nicht verbindlich |
| **Accepted** | Entschieden, verbindlich |
| **Rejected** | Erwogen und verworfen (bleibt dokumentiert) |
| **Superseded by ADR-NNNN** | Durch neueres ADR ersetzt |
| **Deprecated** | Nicht mehr anwendbar |

## Mögliche Entscheidungen (noch nicht erstellt)

| ID | Titel | Domäne | Löst | Blockierend |
| --- | --- | --- | --- | --- |
| [ADR-0001](adr-0001-sampling-method.md) | Stichprobenziehung | data | DAT-01, DAT-02 | nein |
| [ADR-0003](adr-0003-annotation-legend.md) | Legendenannotation | data | DAT-03 | nein |
| [ADR-0004](adr-0004-annotation-inverse.md) | Inversions-Eignung und `n_inv` | perturbations | PER-05, PER-06 | nein |
| [ADR-0005](adr-0005-character-noise.md) | Zeichenrauschen | perturbations | PER-03, PER-04 | nein |
| [ADR-0006](adr-0006-model-config.md) | Modellkonfiguration | inference | MOD-02, MOD-04 | nein |
| [ADR-0007](adr-0007-normalization.md) | Normalisierung und Parsing | answer-processing | ANT-01, ANT-03–05 | nein |
| [ADR-0008](adr-0008-mapverse-metrics.md) | MapVerse-Metriken | metrics | MET-02 | nein |
| [ADR-0009](adr-0009-blind-review.md) | Verblindete Prüfung | answer-processing | ANT-06 | nein |
| [ADR-0010](adr-0010-empty-groups.md) | Leere Gruppen | metrics | MET-04–06 | nein |
| [ADR-0011](adr-0011-statistics.md) | Statistik | statistics | STA-02, STA-03 | nein |
| [ADR-0012](adr-0012-storage-layout.md) | Ablagestruktur | cross-cutting | — | nein |
| [ADR-0013](adr-0013-schema-strictness.md) | Schema-Strenge (frozen, kw_only, keine Koerzierung) | technical | DAT-03 | 2025-11-02 |
| [ADR-0014](adr-0014-loader-scope.md) | Loader erzwingt keine Forschungsanforderungen | technical | — | 2025-11-02 |
| [ADR-0015](adr-0015-csv-format.md) | CSV-Format: Enums, keine Aliase | technical | DAT-02 | 2025-11-02 |
| [ADR-0016](adr-0016-image-path-policy.md) | Bildpfad-Auflösung | technical | PER-01 | 2025-11-02 |
| [ADR-0017](adr-0017-positional-spatial.md) | `Positional` → `Spatial` wird nicht automatisch gemappt | data | DAT-02 | 2025-11-02 |

## Offene Entscheidungen (Proposed)

| ID | Titel | Domäne | Löst | Blockierend |
| --- | --- | --- | --- | --- |
| [ADR-0001](adr-0001-image-licensing.md) | Bildlizenzen | data | DAT-05 | **ja** |
| [ADR-0002](adr-0002-data-loader.md) | Data Loader Implementation | - | nein |

## Entschiedene Entscheidungen (Accepted)

| ID | Titel | Domäne | Löst | Datum |
| --- | --- | --- | --- | --- |

## Verworfene Entscheidungen (Rejected)

| ID | Titel | Verworfen, weil … | Datum |
| --- | --- | --- | --- |
| — | — | — | — |

## So entsteht ein neues ADR

1. Kopiere `template.md` zu `adr-NNNN-kurztitel.md` (NNNN = nächste freie Nummer).
2. Fülle Kontext, Optionen, Entscheidung, Konsequenzen aus.
3. Setze Status auf `Proposed`.
4. Trage das ADR in die Tabelle *Offene Entscheidungen* ein.
5. Öffne einen Pull Request zur Diskussion.
6. Bei Einigung: Status auf `Accepted`, Zeile in die Tabelle *Entschieden* verschieben.

## Konventionen

- Nummern sind monoton und werden nie wiederverwendet.
- Verworfene Entscheidungen bleiben dokumentiert.
- **Eine Accepted-Entscheidung wird nicht inhaltlich editiert.** Kleinere
  Klarstellungen (Tippfehler, Formatierung) sind erlaubt; inhaltliche
  Änderungen erfordern ein neues ADR mit `Ersetzt: ADR-NNNN`.
- Jedes ADR, das eine Anforderung löst, wird von der zuständigen
  Domänenseite aus verlinkt (siehe Abschnitt *Verlinkung*).