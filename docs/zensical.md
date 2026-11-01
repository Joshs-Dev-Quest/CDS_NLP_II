# Zensical
## Basics
Der Dokumentations Ordner ist `docs/`. In dem Ordner können Markdown Files erstellt werden.
In `zensical.toml` können die erstellten Markdown Files verlinkt und organisiert werden.

Unter `nav = [...]` werden die Verlinkungen erstellt. 
Zum Beispiel wird diese Seite so verlinkt:  
`    {"Zensical" = "zensical.md"},`  

Der erste Teil `"Zensical"` zeigt an, wie die Seite in der Navigation heisst.  
Der zweite Teil `= "zensical.md"` sagt aus wo das File sich befindet, welches den Inhalt enthält.  

Es können auch verschachtelte Elemente erstellt werden:  
```toml
nav = [
    {"Overview" = [
        {"Overview 1" = "overview/overview_1.md},
        {"Overview 2" = "overview/overview_2.md},
        ...
    ]},
    {"Zensical" = "zensical.md"}
]
```

Weitere Tutorials und Anleitungen können unter [Zensical.org](https://zensical.org/docs/get-started/) gefunden werden.