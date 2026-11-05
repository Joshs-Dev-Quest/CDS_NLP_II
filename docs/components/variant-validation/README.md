# Variant Validation

Die Variant Validation prüft jede vorbereitete Variante unabhängig durch zwei Teammitglieder, bevor sie in den Datensatz aufgenommen wird.  
Sie erfüllt die Anforderung, dass keine ungeprüfte Variante in die Inferenz gelangt, und protokolliert die Entscheidungen nachvollziehbar.

- **ADR**: [ADR-0003](../../decisions/adr-0003-potato.md)
- **Status:** in [Betrieb](operating.md)  
- **Werkzeug:** Potato (webbasiert)  
- **Konfiguration:** `tools/potato/config.yaml`

## In der Pipeline

```mermaid
flowchart LR
    A["Variant Generation"] --> B[(question_variants.csv)]
    B --> C["Variant Validation<br/><small>Potato · 2 Reviewer</small>"]
    C --> D[(data/annotations/<br/>variant_reviews.jsonl)]
    D --> E["Data Loader"]
    E --> F["Model Inference"]

    classDef store fill:#2e6295,stroke:#1d4060,color:#fff
    classDef container fill:#438dd5,stroke:#2e6295,color:#fff
    class B,D store
    class C container
```