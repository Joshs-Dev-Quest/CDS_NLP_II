# Variant Validation — Betrieb

Diese Seite beschreibt den vollständigen Ablauf vom Merge bis zum Data
Loader: Server starten, Review durchführen, Dissens adjudizieren, Ergebnisse
exportieren, falsche Originalfragen korrigieren, betroffene Varianten
re-reviewen.

## Voraussetzungen

- Repo ist ausgecheckt
- `data/original_questions.csv` und `data/variant_questions.csv` existieren
- `tools/potato-review/config.yaml` und `start.sh` sind vorhanden
- `uv` ist installiert

## Workflow

```mermaid
flowchart TB
    subgraph PREP["1 · Vorbereitung (Admin)"]
        MRG["Merge Script<br/><small>scripts/merging_orig_n_variant_csv.py</small>"]
        RC[(review_combined.csv)]
        SRV["Server starten<br/><small>make review-server</small>"]
    end
    subgraph REVIEW["2 · Review & Adjudication (Team)"]
        R["Potato Review<br/><small>reviewer_1 · reviewer_2</small>"]
        ADJ["Potato Adjudication<br/><small>adjudicator</small>"]
    end
    subgraph EXPORT["3 · Export (Admin)"]
        EXP["Export Script<br/><small>scripts/export_potato_reviews.py</small>"]
        ALL[(all_questions.csv)]
        RES[(resolved_questions.csv)]
        FIX[(original_questions_to_fix.csv)]
    end
    subgraph CURATION["4 · Curation (Team)"]
        CUR["Originalfragen korrigieren<br/>+ Begründung dokumentieren"]
        CL[(curation_log.csv)]
    end
    subgraph RE["5 · Re-Review (optional)"]
        RR["Betroffene Varianten<br/>erneut reviewn"]
    end
    subgraph PIPE["6 · Pipeline"]
        DL["Data Loader"]
        INF["Model Inference"]
    end

    MRG --> RC --> SRV --> R --> ADJ --> EXP
    EXP --> ALL
    EXP --> RES
    EXP --> FIX
    FIX --> CUR
    CUR --> CL
    CUR --> Q{Original<br/>semantisch<br/>geändert?}
    Q -->|ja| RR --> R
    Q -->|nein| DL
    RES --> DL
    DL --> INF

    classDef store fill:#2e6295,stroke:#1d4060,color:#fff
    classDef container fill:#438dd5,stroke:#2e6295,color:#fff
    classDef curation fill:#8ab4d4,stroke:#2e6295,color:#fff
    class RC,ALL,RES,FIX,CL store
    class MRG,SRV,R,ADJ,EXP,DL,INF container
    class CUR,RR curation
```

## 1 Vorbereitung (Admin)

### Merge

Die kombinierte CSV enthält pro Variante den Originalfragetext und die
Bild-URL. Der Merge ist die Voraussetzung für den Review.

```bash
make merge-review
```

Erzeugt `data/review_combined.csv`. Bricht ab, wenn eine Variante keine
Originalfrage findet.

### Server starten

Auf dem Rechner, der den Server hostet:

```bash
make review-server
```

Startet Potato auf `127.0.0.1:8001`. Konfigurierbar über:

| Variable | Default | Bedeutung |
| --- | --- | --- |
| `POTATO_PORT` | `8001` | Port auf dem Server |
| `POTATO_BIND` | `127.0.0.1` | Binding-Adresse |

## 2 Zugriff auf den Review-Server

Der Review-Server bindet standardmäßig an `127.0.0.1` und ist damit **nicht
direkt im Netzwerk erreichbar**. Reviewer:innen leiten den Port über SSH
auf ihren eigenen Rechner weiter. Das ist die sichere Variante: kein
Zugriff von unbeteiligten Rechnern, Authentifizierung über SSH-Schlüssel.

### Warum Port-Weiterleitung statt Netzwerk-Binding?

Wenn Potato an `0.0.0.0:8001` bindet, kann jeder im selben Netzwerk ohne
Login zugreifen. Für ein Forschungswerkzeug mit Annotator:innen-Konten ist
das unnötig riskant. Port-Weiterleitung kombiniert den Komfort von
`http://localhost:8001` im Browser mit der Sicherheit von SSH.

### Einzelne:r Reviewer:in

1. **SSH-Tunnel öffnen** (auf dem eigenen Rechner):

   ```bash
   ssh -L 8001:localhost:8001 <username>@<server>
   ```

   Der Befehl blockiert das Terminal, solange der Tunnel offen ist. Das ist
   normal — lass ihn in einem eigenen Terminal laufen.

2. **Browser öffnen:** `http://localhost:8001`

3. **Konto anlegen:** Beim ersten Login einen Nutzernamen wählen
   (z. B. `rev-1` oder `rev-2`). Potato speichert Annotationen auf dem
   **Server** unter `tools/potato-review/.runtime/<username>/`, nicht auf
   dem eigenen Rechner. Beide Reviewer:innen schreiben in dieselbe
   Potato-Instanz, und die Adjudication-Queue sieht beide.

4. **Tunnel beenden:** `Ctrl+C` im SSH-Terminal oder `exit`.

### Mehrere Reviewer:innen gleichzeitig

Jede:r öffnet eine **eigene** SSH-Session mit eigener Port-Weiterleitung.
Die Weiterleitung findet lokal auf dem jeweiligen Rechner statt und
kollidiert nicht.

| Reviewer:in | Lokaler Port | Befehl |
| --- | --- | --- |
| rev-1 | 8001 | `ssh -L 8001:localhost:8001 rev-1@server` |
| rev-2 | 8001 | `ssh -L 8001:localhost:8001 rev-2@server` |

Beide öffnen `http://localhost:8001`; Potato trennt die Sessions pro Login.

### Port-Konflikt auf dem eigenen Rechner

Falls Port `8001` lokal belegt ist (z. B. durch MLflow), ändere den
**linken** Port:

```bash
ssh -L 8002:localhost:8001 <username>@<server>
```

Browser: `http://localhost:8002`. Der rechte Port (`8001`) bleibt der Port
auf dem Server und darf nicht geändert werden, solange `POTATO_PORT` in der
`Makefile` unverändert ist.

### Alternative: Netzwerk-Zugriff (weniger sicher)

Wenn SSH-Weiterleitung unpraktisch ist und alle Reviewer:innen in einem
vertrauenswürdigen Netzwerk sitzen (z. B. Firmen-VPN):

```bash
make review-server POTATO_BIND=0.0.0.0
```

Dann ist der Server unter `http://<server-ip>:8001` erreichbar.
**Nachteil:** Jede:r im selben Netzwerk kann zugreifen. Nur verwenden, wenn
das Netzwerk kontrolliert ist.

## 3 Server starten

```bash
make review-server          # bindet an 127.0.0.1
make review-server POTATO_PORT=8002
```

Beim Start prüft das Target, ob `data/review_combined.csv` und
`tools/potato-review/config.yaml` existieren. Fehlt eine der Dateien, bricht
es mit einer konkreten Handlungsanweisung ab.

## 4 Review

Jede:r Reviewer:in sieht pro Item:

1. **Karte** (oben) — das unveränderte MapVerse-Bild
2. **Variant** — der zu prüfende Fragetext
3. **Original** — der ursprüngliche Fragetext
4. **Original Answer** — die erwartete Antwort
5. **Question Type** — `paraphrase`, `character_noise` oder `inverse_relation`

Bewertung über `1` (true) oder `2` (false):

- **`true`** — die Variante erhält die Bedeutung, die erwartete Antwort
  bleibt gleich, die Frage ist verwendbar
- **`false`** — die Variante ist nicht eindeutig, verändert die Bedeutung
  oder ist nicht verwendbar

Potato springt nach der Entscheidung zum nächsten Item. Jede Antwort wird
sofort gespeichert.

Beide Reviewer:innen bearbeiten dieselben Items. Potato verteilt sie über
`num_annotators_per_item: 2` automatisch.

## 5 Adjudication

Nachdem beide Reviewer:innen fertig sind, öffnet der/die Adjudikator:in:

```text
http://localhost:8001/adjudicate
```

Die Queue zeigt nur Items mit Dissens (Agreement < `agreement_threshold`,
Default 75 %). Einstimmige Items werden automatisch übernommen.

Für jedes Dissens-Item:

1. Beide Antworten vergleichen
2. Entscheidung treffen
3. Confidence wählen (`high`/`medium`/`low`)
4. Error-Typ markieren (`ambiguous_text`, `meaning_changed`, `not_usable`, `other`)
5. Optional Notizen — **diese Notizen sind die Grundlage für die spätere Curation**
6. Submit

**Zugriff:** Nur Nutzer in `adjudicator_users` in der `config.yaml` dürfen
adjudizieren. Ergänze weitere Nutzer dort und starte den Server neu, damit
die Änderung wirksam wird.

Der/die Adjudikator:in sollte nicht gleichzeitig als Reviewer:in für
dieselben Items gearbeitet haben. Potato zählt Adjudicator-Annotationen
nicht für die Agreement-Berechnung, aber methodisch ist eine dritte Person
sauberer.

## 6 Export

**Hinweis:** `potato.adjudication_export` ist in der aktuell installierten
Potato-Version defekt (`'str' object has no attribute 'config_file'`).
Das Export-Skript liest die Rohdateien direkt und umgeht den Bug.

```bash
make export_questions
```

oder direkt:

```bash
uv run --locked python scripts/export_potato_reviews.py
```

Das Skript liest `user_state.json` (pro Reviewer) und `decisions.json`
(Adjudication) aus `tools/potato-review/.runtime/`. Es schreibt drei CSVs:

| Datei | Inhalt |
| --- | --- |
| `data/annotations/all_questions.csv` | Alle 991 Varianten mit Review-Status, Reviewer-Antworten, Adjudication-Notizen |
| `data/annotations/resolved_questions.csv` | Nur Varianten außerhalb der Adjudication-Queue (einstimmig oder adjudiziert) |
| `data/annotations/original_questions_to_fix.csv` | Pro Originalfrage eine Zeile, wenn mindestens eine Variante mit Notizen abgelehnt wurde |

Die `review_status`-Spalte hat sechs Werte:

| Status | Bedeutung |
| --- | --- |
| `unanimous_true` | Beide Reviewer:innen `true` → Variante genehmigt |
| `unanimous_false` | Beide Reviewer:innen `false` → Variante abgelehnt |
| `adjudicated` | Dissens, Adjudikator:in hat entschieden |
| `in_adjudication` | Dissens, noch nicht adjudiziert |
| `incomplete` | Nur eine:r hat annotiert |
| `no_annotations` | Niemand hat annotiert |

**Direkt nach dem Export committen:**

```bash
git add data/annotations/all_questions.csv \
        data/annotations/resolved_questions.csv \
        data/annotations/original_questions_to_fix.csv
git commit -m "Freeze variant review after adjudication round"
```

Damit ist das Review-Ergebnis gegen Maschinenverlust gesichert. Die
Runtime-Files (`user_state.json`, `project.sqlite`, `decisions.json`) bleiben
lokal — sie sind ephemer und nicht für die Reproduktion nötig.

## 7 Curation

`original_questions_to_fix.csv` enthält pro Originalfrage mit abgelehnten
Varianten: den Originalfragetext, die erwartete Antwort, die Karte, die
Adjudicator-Notizen und die Error-Taxonomie.

Für jede Zeile entscheiden:

| Fall | Vorgehen | Re-Review nötig? |
| --- | --- | --- |
| **Typo** (Bedeutung unverändert) | `original_questions.csv` korrigieren | Nein |
| **Klärung** (Bedeutung präzisiert) | `original_questions.csv` korrigieren + Varianten neu generieren | Ja — betroffene Varianten |
| **Ausschluss** (Frage sachlich falsch) | Frage entfernen, Ersatz aus MapVerse wählen | Ja — Ersatzfrage komplett |

Die Begründung dokumentierst du in `data/curation/original_question_edits.csv`:

```csv
question_id,change_type,before,after,reason,error_taxonomy,affected_variants,reviewer,date
988,clarification,"Where is Jeronimo Monestry?","Where is Jeronimo Monestry relative to the Carriage Museum?","Original ambiguous: relation not specified; map shows west, not north","not_usable;other","988_paraphrase_1;988_paraphrase_2","adjudicator","2025-11-12"
```

Die Spalte `error_taxonomy` kommt direkt aus `original_questions_to_fix.csv`
— so bleibt die Verbindung zwischen Review-Entscheidung und Korrektur
nachvollziehbar.

**Regel:** `reference_answer` niemals korrigieren. Wenn die Antwort falsch
ist, gehört die Frage ausgeschlossen, nicht repariert. Eine korrigierte
Referenzantwort macht MET-01 (Original-Accuracy) zu einem Zirkelschluss.

## 8 Re-Review (nur bei semantischen Änderungen)

Bei Typo-Korrekturen ist kein Re-Review nötig. Bei Klärungen und
Ausschlüssen:

1. Betroffene Varianten aus `variant_questions.csv` entfernen
2. Neue Varianten generieren (Paraphrasen, Rauschen, Inversion)
3. Curation-Log-Eintrag mit `affected_variants` ergänzen
4. Erneut reviewn — entweder als neue Potato-Runde oder mit einer
   separaten Konfiguration, die nur die geänderten Varianten enthält

Nach dem Re-Review `make export_questions` erneut, damit
`all_questions.csv` den finalen Stand widerspiegelt.

## 9 Pipeline-Test

Für einen ersten Pipeline-Test mit den bereits genehmigten Varianten:

```bash
uv run --locked python - <<'PY'
import pandas as pd
df = pd.read_csv("data/annotations/all_questions.csv")
df[df["pipeline_ready"] == "True"].to_csv(
    "data/question_variants.csv", index=False
)
PY

uv run --locked python -m nlp_project
```

Nicht committen — `data/question_variants.csv` ist ein Zwischenartefakt für
den Test. Nach abgeschlossener Curation wird sie aus den kuratierten
Originalen + genehmigten Varianten neu aufgebaut.

## Troubleshooting

| Symptom | Ursache | Lösung |
| --- | --- | --- |
| `bind: Address already in use` | Port 8001 auf dem Server belegt | `make review-server POTATO_PORT=8002` und im SSH-Tunnel anpassen |
| `channel 2: open failed: connect failed` | Potato läuft nicht auf dem Server | Prüfe `make review-server` auf dem Server |
| Browser: `ERR_CONNECTION_REFUSED` | SSH-Tunnel nicht offen | `ssh -L …` in einem Terminal laufen lassen |
| „Not authorized as adjudicator" | Nutzername nicht in `adjudicator_users` | `config.yaml` ergänzen, Server neu starten, neu einloggen |
| Adjudication-Queue leer | `agreement_threshold` zu niedrig oder `max_annotations_per_item < 2` | Config prüfen |
| Export: alle `no_annotations` | Falscher `--runtime-dir` | Pfad prüfen: `tools/potato-review/.runtime` |
| `'str' object has no attribute 'config_file'` | Potato-CLI-Bug | `make export_questions` statt `potato.adjudication_export` |
| `ConfigValidationError: annotation_type` | Typografische Quotes in `config.yaml` | Datei mit ASCII-Quotes neu schreiben |

## Dateireferenz

| Datei | Zweck | Git? |
| --- | --- | --- |
| `tools/potato-review/config.yaml` | Potato-Konfiguration | **ja** |
| `tools/potato-review/layouts/task_layout.html` | Task-Layout | **ja** |
| `tools/potato-review/start.sh` | Startskript | **ja** |
| `tools/potato-review/.runtime/` | Runtime-State (user_state, project.sqlite, decisions) | nein |
| `tools/potato-review/*.sqlite*` | SQLite-Datenbank | nein |
| `tools/potato-review/user_config.json` | Nutzerkonfiguration | nein |
| `tools/potato-review/potato.log` | Server-Log | nein |
| `data/review_combined.csv` | Merge-Ergebnis (regenerierbar) | nein |
| `data/annotations/all_questions.csv` | Vollständiges Review-Ergebnis | **ja** |
| `data/annotations/resolved_questions.csv` | Review ohne offene Adjudication | **ja** |
| `data/annotations/original_questions_to_fix.csv` | Arbeitsliste für Curation | **ja** |
| `data/curation/original_question_edits.csv` | Curation-Log | **ja** |
| `scripts/export_potato_reviews.py` | Export-Skript | **ja** |