# Antwortverarbeitung und Vergleich


| ID | Verbindliche Anforderung | Abnahmekriterium |
| --- | --- | --- |
| ANT-01 | Vor dem Vergleich MÜSSEN Gross-/Kleinschreibung, Leerzeichen und Satzzeichen vereinheitlicht sowie eindeutige Namens- und Zahlvarianten normalisiert werden. | Die Vergleiche verwenden normalisierte Antworten nach festgelegten Regeln. |
| ANT-02 | Rohantwort und normalisierte Antwort MÜSSEN gespeichert werden. | Beide Darstellungen sind je Modellergebnis verfügbar und zuordenbar. |
| ANT-03 | Geschlossene Antworten MÜSSEN nach Normalisierung exakt verglichen werden. | Konsistenz wird anhand exakter Übereinstimmung festgestellt. |
| ANT-04 | Ungeordnete Listen MÜSSEN über Mengengleichheit verglichen werden. Element-F1 ist OPTIONAL. | Die Reihenfolge beeinflusst die Konsistenz ungeordneter Listen nicht; abweichende Elemente führen zu Inkonsistenz. |
| ANT-05 | Rankings MÜSSEN nach Elementen und Reihenfolge verglichen werden; Gleichstände MÜSSEN als Mengen behandelt werden. | Eine geänderte Rangfolge zählt als Abweichung, eine Umordnung innerhalb eines Gleichstands nicht. |
| ANT-06 | Nicht automatisch auswertbare Antworten MÜSSEN zwei Teammitglieder verblindet prüfen. | Für solche Antworten sind die beiden verblindeten Bewertungen dokumentiert. |
| ANT-07 | Fehlende Antworten MÜSSEN als Fehler gelten. | Fehlende Antworten werden nicht als erfolgreiche Fälle gewertet oder stillschweigend aus dem Nenner entfernt; auch übereinstimmend fehlende Antworten gelten nicht als Stabilitätserfolg. |

# Offene Entscheidungen
| Thema | Offene Festlegung |
| --- | --- |
| Verblindete Prüfung | Welche Informationen bei der Bewertung verborgen werden und wie abweichende Bewertungen aufgelöst werden. |
| Normalisierung und Parsing | Zulässige Namens- und Zahlvarianten, Erkennung der Antwortformate sowie genaue Umsetzung der MapVerse-Metriken. |
