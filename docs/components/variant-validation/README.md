# Variant Validation

Die Variant Validation prüft jede vorbereitete Variante unabhängig durch zwei
Teammitglieder, bevor sie in den Datensatz aufgenommen wird. Sie erfüllt
die Anforderung, dass keine ungeprüfte Variante in die Inferenz gelangt,
und protokolliert die Entscheidungen nachvollziehbar.

Nicht eindeutig bestätigte Varianten werden verworfen. Wenn der Review
ergibt, dass die **Originalfrage** falsch oder mehrdeutig ist, wird sie
in einem nachgelagerten Kuratierungsschritt korrigiert und die betroffenen
Varianten erneut reviewt.

- **ADR:** [ADR-0003](../../decisions/adr-0003-potato.md)
- **Status:** in Betrieb — siehe [Betrieb](operating.md)
- **Werkzeug:** Potato (webbasiert)
- **Konfiguration:** `tools/potato-review/config.yaml`

## Requirements satisfied

| ID | Zusammenfassung |
| --- | --- |
| [PER-07](../../requirements/perturbations.md) | Alle Varianten von zwei Teammitgliedern unabhängig geprüft; Dissens wird adjudiziert. |
| [PER-08](../../requirements/perturbations.md) | Jede Variante bleibt ihrer Originalfrage zugeordnet. |

## In der Pipeline

```mermaid
flowchart TD
    VG["Variant Generation"] --> VQ[(variant_questions.csv)]
    VG --> OQ[(original_questions.csv)]
    VQ --> MRG["Merge"]
    OQ --> MRG
    MRG --> RC[(review_combined.csv)]
    RC --> R["Potato Review<br/><small>2 reviewers</small>"]
    R --> ADJ["Adjudication<br/><small>3rd person</small>"]
    ADJ --> EXP["Export"]
    EXP --> OUT[(all_questions.csv<br/>resolved_questions.csv<br/>original_questions_to_fix.csv)]
    OUT --> CUR["Curation<br/><small>fix wrong originals</small>"]
    CUR -->|update| OQ
    CUR -->|if original changed| RR["Re-review<br/>affected variants"]
    RR --> R
    OUT --> DL["Data Loader"]

    classDef store fill:#2e6295,stroke:#1d4060,color:#fff
    classDef container fill:#438dd5,stroke:#2e6295,color:#fff
    classDef curation fill:#8ab4d4,stroke:#2e6295,color:#fff
    class VQ,OQ,RC,OUT store
    class R,ADJ,EXP,DL container
    class CUR,RR curation
```

## Wo finde ich was

| Ich will wissen… | Seite |
| --- | --- |
| Wie starte ich den Review-Server? | [Betrieb & Server starten](operating.md#3-server-starten) |
| Wie greife ich per SSH zu? | [Betrieb & Zugriff](operating.md#2-zugriff-auf-den-review-server) |
| Wie adjudiziere ich Dissens? | [Betrieb & Adjudication](operating.md#5-adjudication) |
| Wie exportiere ich die Ergebnisse? | [Betrieb & Export](operating.md#6-export) |
| Wie korrigiere ich falsche Originalfragen? | [Betrieb & Curation](operating.md#7-curation) |
| Warum Potato und nicht Excel? | [ADR-0003](../../decisions/adr-0003-potato.md) |
