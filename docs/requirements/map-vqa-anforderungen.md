# Anforderungen: Sprachliche Robustheit von Vision-Language-Modellen im Map VQA

## 1. Ziel und Forschungsfragen

Untersucht werden zwei bestehende Vision-Language-Modelle (VLMs) auf einer Teilmenge von MapVerse. Bei unveränderten Karten werden Originalfragen mit sprachlich veränderten Varianten verglichen. Antwortstabilität und fachliche Korrektheit werden getrennt bewertet.

| ID | Forschungsfrage | Erforderliches Ergebnis |
| --- | --- | --- |
| FF1 | Wie stabil bleiben Antworten unter bedeutungserhaltenden Paraphrasen und leichtem Zeichenrauschen? | Invarianz-Rate je Perturbationstyp und Modell sowie gepaarter Vergleich beider Raten. |
| FF2 | Wie häufig passen Modelle ihre Antworten bei der Umkehr räumlicher Beziehungen korrekt an? | Äquivarianz-Rate und zusätzlicher Anteil der Inversionspaare mit zwei korrekten Antworten. |
| FF3 | Wie verteilen sich Invarianz- und Äquivarianzfehler? | Fehlerraten und Fallzahlen nach Kartentyp, Reasoning-Klasse und Legendenbezug. |
| FF4 | Wie hängt Paraphrasenstabilität mit der Korrektheit der Originalantwort zusammen? | Vergleich der Original-Accuracy zwischen stabiler und instabiler Paraphrasengruppe samt Fallzahlen. |

Die im Anhang der Vorlage erwartete positive Beziehung zwischen Stabilität und Korrektheit ist eine Forschungserwartung, kein Abnahmekriterium. Es gibt keine vorgegebene Mindest-Accuracy oder Mindestrobustheit der Modelle.

## 2. Datengrundlage


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| DAT-01 | Die Stichprobe MUSS 150 Originalfragen aus MapVerse umfassen: jeweils 50 zu Choropleth-, Network- und Marker-Karten. | Die Auswahl enthält 150 Originalfragen; die Verteilung beträgt exakt 50/50/50. |
| DAT-02 | Es MÜSSEN die Reasoning-Klassen Visual, Spatial und Comparative berücksichtigt werden. Mehrfachzuordnungen MÜSSEN erhalten bleiben; Other MUSS ausgeschlossen werden. | Klassen sind je Frage dokumentiert, Mehrfachlabels bleiben erhalten und Other ist ausgeschlossen. Der Umgang mit gemischten Other-Labels ist vor der Auswahl zu klären. |
| DAT-03 | Der Legendenbezug MUSS manuell annotiert werden, da MapVerse dafür laut Vorlage keine Metadaten bereitstellt. | Jede ausgewählte Originalfrage ist als Aufgabe mit oder ohne Legendenbezug gekennzeichnet. |
| DAT-04 | Karten- und Frage-IDs MÜSSEN dokumentiert werden. | Jede Originalfrage lässt sich ihrer MapVerse-Frage und Karte eindeutig zuordnen. |
| DAT-05 | Gemäss der im Review mitgeteilten Absprache mit dem Dozenten MUSS bei einer negativen Antwort der MapVerse-Autor:innen innerhalb ihres Datensatzes nach frei nutzbaren Karten gesucht und die Kartenauswahl entsprechend angepasst werden. Bleibt eine Antwort aus, wird im Projekt angenommen, dass die Autor:innen die Bildrechte geprüft haben und die Karten verwendet werden können. | Der Antwortstatus und das daraus folgende Vorgehen sind dokumentiert. Bei einer negativen Antwort ist die freie Nutzbarkeit der ausgewählten Karten belegt. Bei ausbleibender Antwort ist die Grundlage als Projektannahme gemäss Dozentenabsprache dokumentiert. |

## 3. Sprachliche Perturbationen und Qualitätsprüfung


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| PER-01 | Die Karte MUSS für Originalfrage und sämtliche Varianten unverändert bleiben. | Alle Varianten verweisen auf dasselbe unveränderte Kartenbild wie die Originalfrage. |
| PER-02 | Pro Originalfrage MÜSSEN drei menschlich formulierte, bedeutungserhaltende Paraphrasen erstellt werden. | Es liegen 450 geprüfte Paraphrasen vor; die erwartete Antwort bleibt jeweils gleich. |
| PER-03 | Pro Originalfrage MÜSSEN drei Rauschvarianten per Skript an festen Wortpositionen erzeugt werden: je eine Zeichenlöschung, Zeichenverdopplung und Zeichenvertauschung. | Es liegen 450 geprüfte Rauschvarianten vor, je 150 pro Operation; die verwendeten Positionen sind nachvollziehbar. |
| PER-04 | Bei Zeichenrauschen MÜSSEN Ortsnamen, Zahlen, Richtungsangaben und Verneinungen unverändert bleiben. Die erwartete Antwort MUSS gleich bleiben. | Die Prüfung bestätigt den Schutz dieser Bestandteile und den Bedeutungserhalt. |
| PER-05 | Für jede geeignete Richtungsfrage MUSS genau eine Inversionsvariante durch Vertauschen der Bezugsobjekte erstellt werden: „A relativ zu B“ wird zu „B relativ zu A“. | Zu jeder als geeignet ausgewählten Frage existiert ein eindeutig zugeordnetes Inversionspaar. |
| PER-06 | Inversionen MÜSSEN feste, eindeutig umkehrbare Relationen verwenden: Nord/Süd, Ost/West, oberhalb/unterhalb und links/rechts. Die erwartete Umkehr MUSS vorab feststehen. | Für jedes Paar ist die erwartete Antworttransformation vor der Auswertung festgelegt. |
| PER-07 | Alle Varianten MÜSSEN von zwei Teammitgliedern unabhängig geprüft werden. Nicht eindeutig bestätigte Varianten MÜSSEN überarbeitet und erneut geprüft werden. | Jede verwendete Variante besitzt zwei unabhängige Bestätigungen; ungeklärte Varianten gehen nicht in den finalen Versuch ein. |
| PER-08 | Varianten MÜSSEN ihrer Originalfrage zugeordnet werden und dürfen nicht als unabhängige Originalfragen gezählt werden. | Jede Variante hat eine eindeutige Originalzuordnung; die Stichprobe bleibt bei 150 Originalfragen. |

## 4. Modelle und Inferenz


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| MOD-01 | Es MÜSSEN Qwen2.5-VL-7B-Instruct und InternVL3-8B verwendet werden. | Ergebnisse liegen getrennt für beide Modelle vor. |
| MOD-02 | Die Modellrevisionen MÜSSEN vor dem Experiment fixiert werden. | Die konkrete Revision jedes Modells ist festgehalten und bleibt im Experiment unverändert. |
| MOD-03 | Sampling MUSS deaktiviert sein; die Inferenz MUSS Greedy-Dekodierung verwenden. Ein Modelllauf pro Eingabe ist vorgesehen. | Die Inferenzkonfiguration belegt Greedy-Dekodierung ohne Sampling; pro Modell und Eingabe liegt ein auszuwertendes Ergebnis vor. |
| MOD-04 | Die maximale Ausgabelänge MUSS in einem Vorversuch auf den längsten in MapVerse beobachteten Antworttyp kalibriert werden, damit vollständige Listen und Rankings möglich sind. | Der gewählte Grenzwert und die Kalibrierung sind dokumentiert; die geprüften langen Antworten werden nicht durch diesen Grenzwert abgeschnitten. |
| MOD-05 | Beide Modelle MÜSSEN dieselben 150 Originalfragen, 450 Paraphrasen, 450 Rauschvarianten und dieselben geeigneten Inversionsfragen erhalten. | Die Eingabemengen beider Modelle stimmen überein. |
| MOD-06 | Bestehende Modelle MÜSSEN ohne zusätzliches Training verwendet werden. | Der Versuchsablauf umfasst Inferenz und Auswertung ohne Training oder Fine-Tuning. |
| MOD-07 | Die Laufzeit MUSS in einem Vorversuch geschätzt werden. | Eine auf dem Vorversuch beruhende Laufzeitschätzung liegt vor. |

Mit `n_inv` als Anzahl geeigneter Originalfragen für den Inversionstest gilt:

```text
Eingaben pro Modell = 150 + 450 + 450 + n_inv = 1 050 + n_inv
Modellabfragen insgesamt = 2 × (1 050 + n_inv) = 2 100 + 2 × n_inv
0 ≤ n_inv ≤ 150
```

Die Vorlage plant einen GPU-Server mit **zwei A100 mit jeweils 80 GB**. Die dort genannten „wenigen Stunden“ Inferenzzeit sind eine Schätzung und keine zugesicherte Laufzeit. Vorversuche sind im obigen Umfang des Hauptversuchs nicht enthalten.

## 5. Antwortverarbeitung und Vergleich


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| ANT-01 | Vor dem Vergleich MÜSSEN Gross-/Kleinschreibung, Leerzeichen und Satzzeichen vereinheitlicht sowie eindeutige Namens- und Zahlvarianten normalisiert werden. | Die Vergleiche verwenden normalisierte Antworten nach festgelegten Regeln. |
| ANT-02 | Rohantwort und normalisierte Antwort MÜSSEN gespeichert werden. | Beide Darstellungen sind je Modellergebnis verfügbar und zuordenbar. |
| ANT-03 | Geschlossene Antworten MÜSSEN nach Normalisierung exakt verglichen werden. | Konsistenz wird anhand exakter Übereinstimmung festgestellt. |
| ANT-04 | Ungeordnete Listen MÜSSEN über Mengengleichheit verglichen werden. Element-F1 ist OPTIONAL. | Die Reihenfolge beeinflusst die Konsistenz ungeordneter Listen nicht; abweichende Elemente führen zu Inkonsistenz. |
| ANT-05 | Rankings MÜSSEN nach Elementen und Reihenfolge verglichen werden; Gleichstände MÜSSEN als Mengen behandelt werden. | Eine geänderte Rangfolge zählt als Abweichung, eine Umordnung innerhalb eines Gleichstands nicht. |
| ANT-06 | Nicht automatisch auswertbare Antworten MÜSSEN zwei Teammitglieder verblindet prüfen. | Für solche Antworten sind die beiden verblindeten Bewertungen dokumentiert. |
| ANT-07 | Fehlende Antworten MÜSSEN als Fehler gelten. | Fehlende Antworten werden nicht als erfolgreiche Fälle gewertet oder stillschweigend aus dem Nenner entfernt; auch übereinstimmend fehlende Antworten gelten nicht als Stabilitätserfolg. |

## 6. Evaluationsmetriken


Alle Metriken MÜSSEN pro Modell ausgewertet werden. Stabilität und Korrektheit MÜSSEN getrennt bleiben: Eine konsistente Antwort kann falsch sein; eine passende Relationsumkehr beweist nicht, dass beide Antworten korrekt sind.

| ID | Metrik | Verbindliche Berechnung und Ausgabe |
| --- | --- | --- |
| MET-01 | Original-Accuracy | Anteil der 150 Originalfragen mit vollständig korrekter Originalantwort. |
| MET-02 | Formatbezogene Korrektheit | Ergänzend MapVerse-Metriken: Exact Match/Accuracy, Precision/Recall für Listen und Rank-wise Precision für Rankings. |
| MET-03 | Invarianz-Rate (FF1) | Getrennt für Paraphrasen und Zeichenrauschen: Anteil der Originalfragen, bei denen die Originalantwort und **alle drei** Variantenantworten nach den Vergleichsregeln übereinstimmen. Ein Erfolg erfordert die Übereinstimmung aller vier Antworten. |
| MET-04 | Äquivarianz-Rate (FF2) | Anteil der `n_inv` Inversionspaare, deren Antworten der vorab festgelegten Umkehr entsprechen. Zusätzlich separat den Anteil berichten, bei dem beide Antworten korrekt sind. |
| MET-05 | Fehlerverteilung (FF3) | Invarianz- und Äquivarianzfehlerraten nach Kartentyp, Reasoning-Klasse sowie mit/ohne Legendenbezug berichten; Fallzahlen je Gruppe angeben. Mehrfachzuordnungen zu Reasoning-Klassen bleiben erhalten. |
| MET-06 | Consistency-Conditioned Accuracy (FF4) | Anteil korrekter Originalantworten unter den Fragen mit stabilen Paraphrasen berechnen und mit dem entsprechenden Anteil der instabilen Gruppe vergleichen. Beide Gruppengrössen berichten. Ohne stabile Fälle ist die Accuracy der stabilen Gruppe nicht definiert. |

Für FF4 bezeichnet „stabil“ genau das strenge Paraphrasenkriterium aus MET-03. Die Korrektheit bezieht sich auf die Originalantwort, nicht auf einen Mittelwert über Variantenantworten.

## 7. Statistische Auswertung


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| STA-01 | Der Hauptvergleich MUSS je Modell die Differenz der Invarianz-Raten von Paraphrase und Zeichenrauschen untersuchen, gepaart über dieselben Originalfragen. | Pro Modell wird die Differenz mit eindeutig angegebener Subtraktionsrichtung berichtet; die Paarung bleibt erhalten. |
| STA-02 | 95%-Konfidenzintervalle MÜSSEN mit einem gepaarten Cluster-Bootstrap mit 10 000 Wiederholungen berechnet werden. Karten MÜSSEN die Cluster bilden. | Das Resampling erfolgt auf Kartenebene und hält die zugehörigen Fragen und gepaarten Bedingungen zusammen. |
| STA-03 | p-Werte MÜSSEN durch einen zweiseitigen gepaarten Permutationstest auf Kartenebene mit 10 000 Vertauschungen berechnet werden. | Die Vertauschung erfolgt gemeinsam für die gepaarten Bedingungen einer Karte; beide Richtungen werden berücksichtigt. |
| STA-04 | Für die zwei Modelle MUSS die Bonferroni-korrigierte Signifikanzgrenze `p < 0,025` gelten. | Signifikanzentscheidungen verwenden diese Grenze. |
| STA-05 | Weitere Untergruppenanalysen MÜSSEN als explorativ ausgewiesen werden. | Untergruppenergebnisse werden ausdrücklich als explorativ gekennzeichnet. |

## 8. Abnahme und Ergebnisumfang


- [ ] Die Stichprobe erfüllt DAT-01 bis DAT-04 und enthält Karten-IDs, Frage-IDs, Kartentypen, Reasoning-Labels und manuell annotierten Legendenbezug.
- [ ] Der Antwortstatus der MapVerse-Autor:innen und das Vorgehen nach DAT-05 sind dokumentiert: bei negativer Antwort die Auswahl frei nutzbarer Karten aus dem Datensatz, bei ausbleibender Antwort die Projektannahme gemäss Dozentenabsprache.
- [ ] 450 Paraphrasen, 450 Rauschvarianten und `n_inv` Inversionen sind ihren Originalfragen zugeordnet und unabhängig durch zwei Teammitglieder bestätigt.
- [ ] Beide Modellrevisionen, die Dekodierungseinstellungen, die Kalibrierung der Ausgabelänge und die Laufzeitschätzung sind dokumentiert.
- [ ] Für beide Modelle sind alle vorgesehenen Eingaben erfasst; Rohantworten, normalisierte Antworten und fehlende Antworten sind nachvollziehbar.
- [ ] Nicht automatisch auswertbare Antworten wurden durch zwei Teammitglieder verblindet bewertet.
- [ ] Die Auswertung enthält alle Metriken aus Abschnitt 7 und beantwortet FF1 bis FF4 getrennt je Modell.
- [ ] Der Hauptvergleich enthält Ratendifferenz, 95%-Konfidenzintervall, p-Wert und Entscheidung unter der Bonferroni-Grenze.
- [ ] Untergruppenanalysen enthalten Fallzahlen und sind als explorativ gekennzeichnet.
- [ ] Die Ergebnisdarstellung benennt die Grenzen des Versuchs: nur ausgewählte Kartentypen und Modelle, nur eindeutig umkehrbare Relationen, mögliche Bedeutungsfehler in Paraphrasen sowie besondere Vergleichsregeln für Listen und Rankings.

## 9. Offene Festlegungen vor der Durchführung

Die Vorlage spezifiziert folgende Details noch nicht vollständig. Sie sind vor dem jeweils betroffenen Arbeitsschritt festzulegen und zu dokumentieren:

| Thema | Offene Festlegung |
| --- | --- |
| Stichprobenziehung | MapVerse-Version, konkrete Auswahlmethode und gegebenenfalls Zufallsseed; Umgang mit Fragen, die zugleich Other und eine zugelassene Reasoning-Klasse tragen. |
| Bildlizenzen | Antwortstatus der Anfrage und gegebenenfalls Auswahl frei nutzbarer Karten innerhalb des MapVerse-Datensatzes gemäss DAT-05; bei ausbleibender Antwort Dokumentation der mit dem Dozenten abgesprochenen Projektannahme. |
| Annotation | Einheitliche Kriterien für Legendenbezug und Eignung zur Inversion; tatsächliche Anzahl `n_inv`. |
| Zeichenrauschen | Konkrete Wort- und Zeichenpositionen, Erkennung geschützter Bestandteile und Vorgehen bei Fragen ohne geeignete Position. |
| Modellkonfiguration | Konkrete Modellrevisionen, Eingabe-/Promptformat und kalibrierte maximale Ausgabelänge. |
| Normalisierung und Parsing | Zulässige Namens- und Zahlvarianten, Erkennung der Antwortformate sowie genaue Umsetzung der MapVerse-Metriken. |
| Verblindete Prüfung | Welche Informationen bei der Bewertung verborgen werden und wie abweichende Bewertungen aufgelöst werden. |
| Leere Gruppen | Darstellung und Behandlung von `n_inv = 0`, leeren Untergruppen und einer leeren instabilen Paraphrasengruppe; die leere stabile Gruppe ist bereits durch MET-06 geregelt. |
| Statistik | Zufallsseeds und konkrete Bootstrap-/Permutationsimplementierung innerhalb der vorgegebenen Methodik. |
| Ablage | Dateiformate und Ablagestruktur für Stichprobe, Varianten, Prüfprotokolle, Modellergebnisse und Auswertung. |

Die Vorlage schreibt keine konkrete Benutzeroberfläche, Datenbank, Experiment-Tracking-Plattform oder Deployment-Architektur vor. Solche Entscheidungen sind technische Umsetzungsdetails und keine aus dem Forschungsdesign abgeleiteten Anforderungen.
