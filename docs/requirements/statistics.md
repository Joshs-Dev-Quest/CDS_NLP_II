# Statistische Auswertung


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| STA-01 | Der Hauptvergleich MUSS je Modell die Differenz der Invarianz-Raten von Paraphrase und Zeichenrauschen untersuchen, gepaart über dieselben Originalfragen. | Pro Modell wird die Differenz mit eindeutig angegebener Subtraktionsrichtung berichtet; die Paarung bleibt erhalten. |
| STA-02 | 95%-Konfidenzintervalle MÜSSEN mit einem gepaarten Cluster-Bootstrap mit 10 000 Wiederholungen berechnet werden. Karten MÜSSEN die Cluster bilden. | Das Resampling erfolgt auf Kartenebene und hält die zugehörigen Fragen und gepaarten Bedingungen zusammen. |
| STA-03 | p-Werte MÜSSEN durch einen zweiseitigen gepaarten Permutationstest auf Kartenebene mit 10 000 Vertauschungen berechnet werden. | Die Vertauschung erfolgt gemeinsam für die gepaarten Bedingungen einer Karte; beide Richtungen werden berücksichtigt. |
| STA-04 | Für die zwei Modelle MUSS die Bonferroni-korrigierte Signifikanzgrenze `p < 0,025` gelten. | Signifikanzentscheidungen verwenden diese Grenze. |
| STA-05 | Weitere Untergruppenanalysen MÜSSEN als explorativ ausgewiesen werden. | Untergruppenergebnisse werden ausdrücklich als explorativ gekennzeichnet. |


# Offene Entscheidungen
| Thema | Offene Festlegung |
| --- | --- |
| Statistik | Zufallsseeds und konkrete Bootstrap-/Permutationsimplementierung innerhalb der vorgegebenen Methodik. |
