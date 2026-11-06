# Überblick

Dieses Projekt untersucht sprachliche Robustheit bei Map VQA. Die Modelle,
Pipeline, Ergebnisablage, optionale MLflow-Anbindung und Pilot-Werkzeuge sind
lokal implementiert. GPU-Kompatibilität, tatsächliche Laufzeiten und die finale
Kalibrierung müssen auf dem Server nachgewiesen werden.

| Einstieg | Inhalt |
| --- | --- |
| [Setup und Validierung](setup/00-setup.md) | Lokale Installation, Tests und noch ausstehende GPU-Prüfungen |
| [Anforderungen](requirements/map-vqa-anforderungen.md) | Forschungsdesign und verbindliche Abnahmekriterien |
| [Komponenten](components.md) | Implementierungsstatus und Architektur |
| [Data Loader](components/data-loader/00-data-loader.md) | CSV-Schemata, Beziehungen und Bildpfade |
| [Models](components/models/00-models.md) | Konfiguration, gemeinsame Schnittstelle und Adapter |
| [Pipeline und Ergebnisse](components/pipeline/00-pipeline.md) | CLI, Dateiformate, Kalibrierungs- und Laufzeitpilot |
| [MLflow](components/mlflow/00-mlflow.md) | Lokaler Server, SSH, Slurm, UI und Wiederherstellung |
| [Contribution](CONTRIBUTION.md) | Branch-, Commit- und PR-Konventionen |
| [Zensical](zensical.md) | Dokumentation pflegen und bauen |

Für den normalen Arbeitsablauf sind keine Container nötig. Tests verwenden
Mocks beziehungsweise Fake-Adapter; nur ausdrücklich gestartete GPU-Kommandos
laden Modellgewichte. `max_new_tokens=1024` bleibt bis zur realen Kalibrierung
**provisorisch**.
