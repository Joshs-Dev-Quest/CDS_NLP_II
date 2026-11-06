# Zensical

## Lokal starten und bauen

Die Quellen liegen in `docs/`, die Navigation in `zensical.toml`. Vom Repository-Root:

```bash
uv sync --locked
make doc
```

Für einen einmaligen Build mit Linkprüfung:

```bash
uv run --locked zensical build
```

Die generierten Seiten unter `docs/site/` werden nicht versioniert.

## Struktur einer Komponente

Jede größere Komponente hat einen eigenen Ordner mit einer Übersichtsseite
`00-<komponente>.md` und thematischen Unterseiten. Die Übersicht erklärt Zweck,
Status, Ein-/Ausgaben und Lesereihenfolge. Detailseiten dokumentieren Verhalten,
Felder, konkrete Kommandos, Tests und verbleibende Validierung.

Beispiel für die bestehende Model-Komponente:

```toml
nav = [
    {"Models" = [
        {"Models" = "components/models/00-models.md"},
        {"Configuration" = "components/models/configuration.md"},
        {"Shared Interface" = "components/models/interface.md"},
        {"Qwen Adapter" = "components/models/qwen.md"},
        {"InternVL Adapter" = "components/models/internvl.md"}
    ]}
]
```

Diese Struktur wird ebenso für Data Loader, Pipeline & Results und MLflow
verwendet. Setup & Validation bündelt Installation und Server-Abnahme.

## Dokumentation pflegen

- Jede neue fachliche Seite in der passenden Navigationsgruppe verlinken.
- Relative Links von der aktuellen Markdown-Datei aus auflösen und beim
  Verschieben von Seiten sämtliche Querverweise aktualisieren.
- Auf existierende Anforderungsabschnitte verweisen; geplante Komponenten
  ausdrücklich als geplant kennzeichnen und keine Links auf erfundene Seiten anlegen.
- Shell-Kommandos vom Repository-Root dokumentieren und Platzhalter benennen.
- Lokale Mock-/Fake-Tests, echte MLflow-Tests ohne Modelle und tatsächliche
  GPU-Messungen unterscheiden. Keine erfolgreiche GPU-Validierung behaupten,
  solange sie nicht durch gespeicherte Runs und Prüfprotokolle belegt ist.
- Nach Änderungen bauen und fehlende Seiten/Anker beheben. Anforderungen,
  Quelldateien und CLI-Hilfe als Referenz für Feldnamen und Flags verwenden.

Weitere Beispiele bietet die [offizielle Zensical-Dokumentation](https://zensical.org/docs/get-started/).
