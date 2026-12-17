# Komponenten

Übersicht der Komponenten, ihres Implementierungsstatus und der Architektur.

## Status der Komponenten

| Komponente | Requirements | Status |
| ---------- | ------------ | ------ |
| Question Selection | DAT-01, DAT-02, DAT-04 | geplant |
| Variant Generation | PER-01 – PER-06, PER-08 | geplant |
| Variant Validation | PER-07 | geplant |
| [Data Loader](../components/data-loader/README.md) | (structural — supports DAT-04) | **implementiert** |
| [Model Inference](../components/models/README.md) | MOD-01 – MOD-07 | lokal implementiert; GPU-Validierung und Messungen ausstehend |
| [Pipeline & Results](../components/pipeline/README.md) | MOD-03 – MOD-07, ANT-07 | CLI, Ablage und Pilot-Berichte implementiert; reale Kalibrierung ausstehend |
| [MLflow](../components/mlflow/README.md) | technische Umsetzung | implementiert; mit Fake-Adaptern gegen lokalen Server getestet |
| Manual Adjudication | ANT-06, ANT-07 | geplant |
| [Evaluation / Scoring](evaluation/README.md) | ANT-01 – ANT-05, MET-01 – MET-04, MET-06 | Original Accuracy, Robustheit und Formatmetriken implementiert; manuelle Adjudikation und Untergruppenstatistik ausstehend |
| Statistics | STA-01 – STA-05 | geplant |
| Figures & Report | MET-05, Section 8 | geplant |

Siehe [Setup und Validierung](../setup/README.md) für die Trennung zwischen lokalen Prüfungen und realen GPU-Nachweisen. Die Auswahl des finalen Datensatzes, die Prüfung der Varianten sowie Scoring und Statistik sind eigenständige Arbeitsschritte.

## Architekturdiagramm
```mermaid
flowchart LR
    %% C4-like styling
    classDef person fill:#08427b,stroke:#052e56,color:#fff
    classDef ext fill:#999,stroke:#666,color:#fff
    classDef container fill:#438dd5,stroke:#2e6295,color:#fff
    classDef store fill:#2e6295,stroke:#1d4060,color:#fff

    subgraph Actors["Actors"]
        researcher("Researcher<br/><small>runs stages · analyzes</small>"):::person
        annotator("Annotator<br/><small>labels data · reviews answers</small>"):::person
    end

    subgraph External["External Systems"]
        mapverse("MapVerse<br/><small>upstream dataset</small>"):::ext
        hf("Hugging Face Hub<br/><small>model weights · pinned revisions</small>"):::ext
    end

    report("Report writing<br/><small>LaTeX · 8 chapters · tables · figures</small>"):::container

    subgraph System["Map VQA Robustness Experiment"]
        direction LR
        selection("Question sampling<br/><small>Python · 150 Qs · stratified · seeded</small>"):::container
        preparation("Variant generation<br/><small>Python · legend · paraphrases · noise · inversions</small>"):::container
        loader("Dataset validation<br/><small>Python · exists · schema · IDs · links · images</small>"):::container
        inference("Model inference<br/><small>Python · Slurm/uv · 2 models × all Qs → JSONL</small>"):::container
        review("Manual adjudication<br/><small>Python · unparseable answers only</small>"):::container
        analysis("Scoring & statistics<br/><small>Python · normalize · match · metrics · bootstrap CI</small>"):::container
        dataset[("Dataset & results<br/><small>CSV + JSONL · inputs · raw answers · scores</small>")]:::store
    end

    researcher --> selection
    researcher --> inference
    researcher --> analysis
    annotator --> preparation
    annotator --> review

    selection --> mapverse
    inference --> hf

    selection --> dataset
    preparation --> dataset
    dataset --> loader
    loader --> inference
    inference --> dataset
    dataset --> review
    review --> dataset
    dataset --> analysis
    analysis --> report
```
