# ADR-0003: Manuelles Review der Varianten mit Potato

> **TL;DR:** Varianten werden mit dem webbasierten Annotationstool Potato
> reviewt. Jede:r Reviewer:in sieht Bild, Variante, Original und richtige Antwort und entscheidet
> binär. Potato speichert pro Reviewer getrennt, das Ergebnis wird als JSONL
> exportiert und in `data/annotations/` committet.

- **Status:** Accepted
- **Datum:** 04.11.2025
- **Entscheider:innen:** @Jo @Mi
- **Domäne:** perturbations
- **Löst Anforderungen:** PER-07, PER-08
- **Blockierend:** nein

## Kontext

Die Anforderungen verlangen in PER-07, dass jede verwendete Variante von zwei Teammitgliedern unabhängig geprüft wird.  
Nicht eindeutig bestätigte Varianten müssen überarbeitet und erneut geprüft werden.  
Insgesamt sind 991 Varianten zu reviewen (450 Paraphrasen + 450 Rauschvarianten + `n_inv` Inversionen).

Jede Entscheidung braucht:
- den Fragetext der Variante,
- den Fragetext des Originals (zum Vergleich),
- das Kartenbild (unverändert, siehe PER-01),
- die Antwort des MapVerse Datensatzes
- eine binäre Entscheidung pro Reviewer:in.

Die Randbedingungen:
- Zwei Reviewer:innen dürfen sich nicht gegenseitig beeinflussen.
- Die Ergebnisse müssen maschinell weiterverarbeitbar sein (für die Auswertung in MET-03, MET-04).
- Das Team arbeitet bereits mit Python/uv im Repo. Ein zusätzlicher Tool-Stack ist akzeptabel, aber nicht willkommen.
- Die MapVerse-Bilder liegen extern (GitHub-Repo), nicht lokal.

## Betrachtete Optionen

1. **Tabellenkalkulation (Excel/Nextcloud, eine Spalte `review`).**
    - *Vorteile:* Kein neues Tool, vertraut, sofort verfügbar.
    - *Nachteile:* Bilder sind in CSV-Zellen praktisch nicht darstellbar (nur als Formel-Hack oder manuell verlinkt). 
    Zwei Reviewer:innen können nicht gleichzeitig an derselben Zeile arbeiten, ohne sich zu überschreiben. 
    Keine automatische Zuweisung.
    Keine Zeilen-Historie.

2. **Eigenbau (Streamlit-App mit `st.data_editor`).**
    - *Vorteile:* Volle Kontrolle; passt exakt zum Anwendungsfall.
    - *Nachteile:* ~100 Zeilen Code plus Tests, die gepflegt werden müssen Multi-User-Authentifizierung, State-Persistenz und Export müssten selbst gebaut werden. 
    Für 991 Zeilen einmaliger Review nicht verhältnismäßig.

3. **Leichtgewichtige CSV-Reviewer (yunomi, Bookify).**
    - *Vorteile:* Minimaler Setup-Aufwand.
    - *Nachteile:* Keine native Bildanzeige (nur Spalten-Preview).
    Per-Zeile-Ansicht oft nur rudimentär.
    Keine robuste Multi-User-Trennung.

4. **Label Studio.**
    - *Vorteile:* Sehr flexibel, aktive Community.
    - *Nachteile:* Docker/Server-Setup, XML-Konfiguration, deutliches Overkill für eine boolesche Entscheidung pro Zeile.

5. **Potato (gewählt).**
    - *Vorteile:* Python-basiert, läuft mit dem vorhandenen `uv`.
    Native Bildanzeige per URL.
    Multi-User mit getrenntem State pro Reviewer:in.
    JSONL-Export direkt von pandas lesbar.
    Deklarative YAML-Konfiguration, die ins Repo gehört.
    - *Nachteile:* Ein weiteres Werkzeug im Stack.
    Potato ist nicht Teil des Python-Packages, sondern ein separater Prozess.
    Die Lernkurve für Reviewer:innen ist nicht null.

## Entscheidung

Wir wählen Potato, weil es als einziges der betrachteten Werkzeuge Bildanzeige, Multi-User-Trennung und einen strukturierten Export ohne Eigenbau kombiniert. 
Die Konfiguration ist deklarativ, versionierbar und simpel. 
Der Server startet über `make review` in einem separaten Prozess, ohne die Python-Pipeline zu beeinflussen.

Konkrete Festlegungen:

- **Konfiguration:** `tools/potato-review/config.yaml`
- **Layout:** `tools/potato-review/layouts/task_layout.html`
- **Runtime-State:** `tools/potato/.runtime/` (gitignored)
- **Frozen Export:** `data/annotations/variant_reviews.jsonl` (committed)
- **Ein einziges Annotationsschema `review`** mit `true`/`false`-Radio-Buttons (Tastaturkürzel `1`/`2`).
- **`num_annotators_per_item: 2`** — beide Reviewer:innen sehen dasselbe Feld, Potato speichert die Antworten unter ihren jeweiligen Logins.
- **Bilder über `image_url`** (raw.githubusercontent.com), nicht lokal.
- **`instance_display`** zeigt Bild → Variante → Original → Antwort, vertikal.
- **Merge-Schritt** vor dem Review: `scripts/merging_orig_n_variant_csv.py` joint Original- und Varianten-CSV über `original_question_id` →
  `question_id` und ergänzt `original_question` und `image_url`.

## Konsequenzen

**Positiv:**
- Reviewer:innen sehen Bild und beide Fragetexte auf einem Screen.
- Zwei unabhängige Reviews sind im Export sauber getrennt (PER-07 erfüllt).
- Der Export ist JSONL und direkt mit pandas lesbar. Er fließt ohne Zwischenschritt in die Auswertung.
- Die Konfiguration ist im Repo und damit reproduzierbar.
- Kein eigener Code für Authentifizierung, State und Export.

**Negativ:**
- Ein weiterer Server-Prozess (`make review` auf Port 8001) neben MLflow.
- Reviewer:innen müssen ein Konto anlegen und sich mit der Oberfläche vertraut machen.
- Die Trennung zwischen `.runtime/` (ephemeral) und `data/annotations/` (frozen) erfordert einen bewussten manuellen Kopierschritt pro Runde.

**Risiken:**
- **Bild-URLs brechen:** Wenn MapVerse das Repo umbenennt oder die
  Bildpfade ändert, sind alle 991 Reviews blockiert. Gegenmaßnahme: vor
  jeder Review-Runde einen Smoke-Test auf 5 URLs.
- **Konfigurationsänderung mitten in einer Review-Runde:** Potato cached
  Tasks in `project.sqlite`. Wenn `config.yaml` während einer offenen Runde
  geändert wird, können `instance_id`s neu vergeben werden und der State
  brechen. Gegenmaßnahme: Review-Runden als abgeschlossen markieren, bevor
  die Konfiguration geändert wird.
- **Verwechslung von `true`/`false` mit `approved`/`rejected`:** Der
  Export verwendet die Werte, die in `labels` stehen. Wenn später jemand
  das Label umbenennt, brechen Auswertungsskripte. Gegenmaßnahme: Label-
  Werte sind Teil des Datenvertrags und werden in `data/annotations/README.md`
  dokumentiert.

## Verwandt

- Anforderungen: PER-07 (zwei unabhängige Reviews), PER-08 (Varianten sind keine eigenständigen Fragen)
- Komponenten: [Variant Validation](../components/variant-validation/README.md)
- Ersetzt: -
- Ersetzt durch: -
- Verwandte ADRs: -