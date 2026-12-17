
# Betrieb

Diese Seite beschreibt, wie der Review-Server gestartet, benutzt und
archiviert wird. Sie richtet sich an die Person, die den Review organisiert
(Admin) und an die beiden Reviewer:innen.

## Voraussetzungen

- Das Repo ist ausgecheckt, `data/` enthält `original_questions.csv` und `variant_questions.csv`  
- `tools/potato/config.yaml` ist vorhanden

## Zugriff auf den Review-Server

Der Review-Server läuft auf einem zentralen Rechner (im Folgenden „Server"). Potato bindet standardmäßig an `127.0.0.1:8001`, ist also **nicht direkt im Netzwerk erreichbar**.  
Stattdessen leitet jede:r Reviewer:in den Port über eine SSH-Verbindung auf den eigenen Rechner weiter.   
Das ist die sichere Variante. Kein Zugriff von unbeteiligten Rechnern, Authentifizierung über SSH-Schlüssel.  

### Warum Port-Weiterleitung statt Netzwerk-Binding?

Wenn Potato an `0.0.0.0:8001` bindet, kann jeder im selben Netzwerk zugreifen ohne Login, ohne SSH.  
Für ein Forschungswerkzeug mit Annotator:innen-Konten ist das unnötig riskant.  
Port-Weiterleitung kombiniert den Komfort von `http://localhost:8001` im Browser mit der Sicherheit von SSH.

### Einzelne:r Reviewer:in

1. **SSH-Tunnel öffnen** (auf dem eigenen Rechner):

   ```bash
   ssh -L 8001:localhost:8001 <username>@<server>
   ```

   Der Befehl blockiert das Terminal, solange der Tunnel offen ist.  
   Das ist normal, lass ihn in einem eigenen Terminal laufen.

2. **Browser öffnen:** `http://localhost:8001`

3. **Konto anlegen:** Beim ersten Login wählst du einen Nutzernamen (z. B. `rev-1` oder `rev-2`).  
  Potato speichert deine Annotationen auf dem **Server** unter `tools/potato-review/.runtime/<username>/`, nicht auf deinem Rechner.  
  Genau das ist gewünscht, beide Reviewer:innen schreiben in dieselbe Potato-Instanz, und die Adjudication-Queue sieht beide. 

4. **Tunnel beenden:** `Ctrl+C` im SSH-Terminal oder `exit`.

### Mehrere Reviewer:innen gleichzeitig

Jede:r Reviewer:in öffnet eine **eigene** SSH-Session mit eigener Port-Weiterleitung.  
Das funktioniert parallel ohne Konflikte, weil die Weiterleitung lokal auf dem jeweiligen Rechner stattfindet.  

| Reviewer:in | Lokaler Port | Befehl |
| --- | --- | --- |
| rev-1 | 8001 | `ssh -L 8001:localhost:8001 rev-1@server` |
| rev-2 | 8001 | `ssh -L 8001:localhost:8001 rev-2@server` |

Beide öffnen danach `http://localhost:8001`, aber jede:r sieht nur die eigene Ansicht, weil Potato die Sessions pro Login trennt.

### Port-Konflikt auf dem eigenen Rechner

Falls Port `8001` lokal bereits belegt ist (z. B. durch MLflow), ändere den **linken** Port:

```bash
ssh -L 8002:localhost:8001 <username>@<server>
```

Dann im Browser `http://localhost:8002` öffnen.  
Der rechte Port (`8001`) bleibt der Port auf dem Server und darf nicht geändert werden, solange `POTATO_PORT` in der `Makefile` unverändert ist.

### Alle Nutzer auf dem Server

Wenn mehrere Personen **direkt auf dem Server** eingeloggt sind (z. B. per SSH ohne Port-Weiterleitung), erreichen sie den Server über `http://127.0.0.1:8001` in ihrem jeweiligen Browser, sofern der Server auf demselben Rechner läuft.  
Das ist genau die localhost-Bindung: **alle lokalen Nutzer:innen** können zugreifen, aber **niemand von außerhalb** ohne SSH-Tunnel.

### Alternative: Netzwerk-Zugriff (weniger sicher)

Wenn SSH-Weiterleitung unpraktisch ist und alle Reviewer:innen in einem vertrauenswürdigen Netzwerk sitzen (z. B. Firmen-VPN):

```bash
make review-server POTATO_BIND=0.0.0.0
```

Dann ist der Server unter `http://<server-ip>:8001` erreichbar.   
**Nachteil:** Jede:r im selben Netzwerk kann zugreifen.  
Nur verwenden, wenn das Netzwerk kontrolliert ist.

### Fehlerbehebung

| Symptom | Ursache | Lösung |
| --- | --- | --- |
| `bind: Address already in use` | Port 8001 auf dem Server belegt | `make review-server POTATO_PORT=8002` und im SSH-Tunnel anpassen |
| `channel 2: open failed: connect failed` | Potato läuft nicht auf dem Server | Prüfe, ob `make review-server` auf dem Server läuft |
| Browser zeigt `ERR_CONNECTION_REFUSED` | SSH-Tunnel nicht offen | `ssh -L …` in einem Terminal laufen lassen |
| "Not authorized" nach Login | Potato hat einen anderen State | Prüfe `POTATO_CONFIG` und `output_annotation_dir` |