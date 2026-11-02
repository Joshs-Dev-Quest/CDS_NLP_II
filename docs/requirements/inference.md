# Modelle und Inferenz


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

# Offene Entscheidungen
| Thema | Offene Festlegung |
| --- | --- |
| Modellkonfiguration | Konkrete Modellrevisionen, Eingabe-/Promptformat und kalibrierte maximale Ausgabelänge. |
