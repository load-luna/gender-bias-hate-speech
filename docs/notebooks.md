# Notebooks

Die Notebooks im Ordner `notebooks/` decken getrennte Phasen des Arbeitsablaufs ab. Für Trainingsläufe ist `run_experiments.ipynb` der Einstiegspunkt. Die übrigen Notebooks lesen überwiegend vorhandene Daten oder Ergebnisse und führen Analysen bzw. Exporte durch.

## `run_experiments.ipynb` – Experimente planen und starten

Definiert die YAML-Bausteine, Methoden, Seeds und Hyperparameter für einen Versuchsplan. Das Notebook zeigt zunächst die erzeugten Konfigurationen als Tabelle; danach kann die Schleife die einzelnen Läufe nacheinander an `run_experiment` übergeben. Jeder Lauf startet ein neues Modell und speichert eigene Artefakte. Ein Fehler stoppt die Schleife, bereits abgeschlossene Läufe bleiben erhalten.

Wichtige Einstellungen im Notebook:

- `EXPERIMENT_NAME`: gemeinsamer Name des Experimentblocks.
- `METHODS`, `COMBINE_METHODS`, `INCLUDE_BASELINE`: Auswahl der Mitigationen und Methoden-Kombinationen.
- `SEEDS`: Trainings-Seeds.
- `RUN_TEST`: Testauswertung für die Läufe aktivieren oder deaktivieren.
- `OVERRIDES`, `HYPERPARAMETERS`, `METHOD_HYPERPARAMETERS`: Einzelwerte und Parametergrids.

Das Notebook sollte aus dem Repository-Stamm oder mit korrekt gesetztem Projektpfad ausgeführt werden. Relativpfade in den Konfigurationen beziehen sich auf den Projektstamm. Prüfe die Plan-Tabelle vor dem Training, vor allem die Anzahl der erzeugten Runs und die jeweils aufgelösten Mitigationsparameter.

## `bias_analysis.ipynb` – Ergebnisse sichten und exportieren

Ein interaktives Notebook zum Auffinden und Anzeigen gespeicherter CSV-Dateien in einem Ergebnisordner. Es unterstützt die Auswahl von Ergebniskategorien und Tabellentypen sowie den Vergleich von Runs. Vergleichstabellen können für LaTeX ausgegeben werden. Die Notebook-Ausgaben sind Analyseansichten; Quelldateien der Runs werden dadurch nicht ersetzt.

## `performance_fairness_curve.ipynb` – Performance-Fairness-Kurven

Vergleicht zwei auswählbare Kennzahlen für gespeicherte Runs oder Checkpoints. Im Checkpoint-Modus werden die Werte eines Trainingslaufs entlang der Epochen verbunden. Die interaktive Auswahl erlaubt Run-Auswahl, Achsenmetriken und Achsenbereiche. Eine Utopia-Auswertung ordnet Punkte nach ihrem Abstand zum aus den besten Achsenwerten gebildeten Referenzpunkt.

Für die Interpretation ist wichtig, dass die Checkpoint-Kurven den Verlauf auf dem Validierungssplit zeigen; sie dienen der Darstellung des Trainingsverlaufs und sind von der finalen Testauswertung zu unterscheiden. Die Richtung der Kennzahl (zu maximieren oder minimieren) ist bei der Auswahl der Achsen zu berücksichtigen.

## `aggregate_seed_runs.ipynb` – Runs über Seeds aggregieren

Prüft die gespeicherten Run-Konfigurationen auf Vergleichbarkeit und kontrolliert, ob die Vorhersagen dieselben Testbeispiele betreffen. Metriken werden je Seed aus den jeweiligen gespeicherten Vorhersagen berechnet und danach über Seeds mit Mittelwert und Stichproben-Standardabweichung zusammengefasst. Wenn alle Runs gepaarte Counterfactual-Vorhersagen enthalten, werden auch diese Metriken je Seed und aggregiert berechnet.

Das Aggregat ergänzt die Quelldaten, statt die einzelnen Run-Dateien zu ersetzen. Nutze nur Läufe mit gleicher Daten-, Split-, Modell- und Evaluationsgrundlage; abweichende Einstellungen werden bei der Konfigurationsprüfung sichtbar.

## `its_analysis.ipynb` – Gender-Labeling auf BiasBios prüfen

Untersucht das lexikonbasierte, an ITS angelehnte Gender-Labeling anhand der BiasBios-Splits. Das Notebook vergleicht Label für mehrere Textfelder (unter anderem Original- und bereinigte Texte) mit den in BiasBios vorhandenen Gender-Angaben und zeigt Beispiele für Fehlzuordnungen, Gleichstände und nicht erkannte Begriffe. Es benötigt die BiasBios-Dateien lokal unter `data/raw/BiasBios/`; diese Daten sind nicht Teil der regulären Experimentkonfiguration.

## Empfohlene Reihenfolge

1. Einmalig Umgebung und Datensatz vorbereiten.
2. (Optional) `its_analysis.ipynb` zur Prüfung der Gender-Labeling-Heuristik verwenden.
3. Experimentplan und Trainingsläufe in `run_experiments.ipynb` erstellen.
4. Ergebnisse in `bias_analysis.ipynb` sichten.
5. Kennzahlverläufe und Trade-offs mit `performance_fairness_curve.ipynb` untersuchen.
6. Vergleichbare Seeds mit `aggregate_seed_runs.ipynb` zusammenfassen.

Notebook-Zellen können zustandsbehaftet sein. Für nachvollziehbare Resultate empfiehlt sich ein Neustart des Kernels und die Ausführung der Zellen in Reihenfolge, insbesondere nach Änderungen an Quellcode oder Konfigurationen.
