# Gender Bias in Hate-Speech-Klassifikation

Dieses Repository enthält die Codebasis und Analyse-Notebooks für eine Bachelorarbeit zu Gender Bias in binären, BERT-basierten Hate-Speech-Klassifikatoren. Untersucht werden Gruppenunterschiede und die Reaktion von Modellvorhersagen auf kontrollierte Änderungen von Gender-Begriffen.

## Projektübersicht

Die Experimentpipeline vergleicht eine Baseline mit drei Mitigation-Ansätzen:

- **Resampling:** Ausgleich der Gender-Gruppen innerhalb der Klassen.
- **CDA (Counterfactual Data Augmentation):** Ergänzung geeigneter Trainingsbeispiele durch Gender-Swaps.
- **CLP (Counterfactual Logit Pairing):** Zusatzverlust, der die Modell-Ausgaben für Original- und Counterfactual-Beispiele ähnlicher macht.

Die Hauptläufe verwenden `bert-base-uncased` mit LoRA. Modell, Datensatz, Training, Evaluation und Mitigation werden aus YAML-Dateien zusammengesetzt. Die Ergebnisanalyse umfasst unter anderem Makro-F1, gruppenbezogene Performance- und Fehlerkennzahlen, Counterfactual-Metriken mit Bootstrap-Konfidenzintervallen sowie Performance-Fairness-Kurven.

## Projektstruktur

```text
configs/       Modell-, Trainings-, Datensatz-, Evaluations- und Mitigation-Konfigurationen
data/raw/      Lokale Eingabedaten (nicht alle Datensätze sind im Git-Repository enthalten)
data/processed/ Gespeicherte Split-Zuordnungen und vorbereitete Daten
docs/          Notebook- und Architektur-Dokumentation
notebooks/     Experimente und nachgelagerte Analysen
src/data/      Laden, Bereinigung, Gender-Labeling, Splits und Tokenisierung
src/experiments/ Konfiguration, Versuchsplanung und Run-Steuerung
src/mitigation/ Resampling, CDA und CLP
src/training/  Modell, Trainer, Vorhersage und Loss-Diagnostik
src/evaluation/ Klassifikation, Fairness, Counterfactuals, Bootstrap und Export
results/       Generierte Run-Artefakte (lokal, nicht versioniert)
tests/         Automatisierte Prüfungen
```

Eine detaillierte Darstellung der Verarbeitungsschritte steht in [docs/architecture.md](docs/architecture.md); die Aufgaben der Notebooks sind in [docs/notebooks.md](docs/notebooks.md) beschrieben.

## Systemvoraussetzungen

- Python **3.10 oder neuer**; für eine reproduzierbare Umgebung empfiehlt sich eine eigene virtuelle Umgebung.
- Git und JupyterLab oder Jupyter Notebook.
- Genügend Speicherplatz für Datensatz, Modell-Cache und Run-Ausgaben. Die BERT-Gewichte werden beim ersten Lauf von Hugging Face geladen.
- Für Training wird eine CUDA-fähige NVIDIA-GPU empfohlen. CPU-Ausführung ist möglich, kann bei den vorgesehenen Datensatzgrößen aber sehr langsam sein.
- Zugriff auf die Datenquelle: Die Standardkonfiguration `configs/datasets/3D_combined.yaml` erwartet `data/raw/3DatasetsCombined.csv`. Weitere, nicht mitgelieferte oder eingeschränkte Datensätze müssen separat beschafft und in der passenden Datensatzkonfiguration eingetragen werden.

Die zentralen Abhängigkeiten und die auf Megamouth verwendeten Versionen stehen in `requirements.txt`. PyTorch wird separat installiert, weil die passende Version von Betriebssystem, GPU und CUDA abhängt. Auf Megamouth ist `torch 2.1.1+cu121` bereits verfügbar.

## Installation

Im Repository-Stammverzeichnis (PowerShell-Beispiel):

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Installiere PyTorch separat passend zu deiner Hardware, bevor du die Experimente startest. Auf Megamouth wird die bereitgestellte Installation `torch 2.1.1+cu121` verwendet; in einer neuen Umgebung wählst du das passende Paket über die offizielle PyTorch-Installationsauswahl.

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Installiere PyTorch separat passend zu deiner Hardware, bevor du die Experimente startest. Auf Megamouth wird die bereitgestellte Installation `torch 2.1.1+cu121` verwendet; in einer neuen Umgebung wählst du das passende Paket über die offizielle PyTorch-Installationsauswahl.

Lege den verwendeten Datensatz am in der YAML-Datei angegebenen Ort ab oder passe `dataset.local.path` in einer eigenen bzw. angepassten Konfiguration an. Relative Daten- und Konfigurationspfade werden vom Projektstamm aus aufgelöst. Große Datensätze, Modellgewichte und Ergebnisse sollten nicht versehentlich eingecheckt werden.

## Ausführung

1. Starte Jupyter im Repository-Stamm:

   ```bash
   jupyter lab
   ```

2. Öffne `notebooks/run_experiments.ipynb`. Wähle dort den Experimentnamen, die Mitigationen, Seeds und Konfigurationsdateien aus.
3. Prüfe den erzeugten Versuchsplan, bevor du die Trainingszelle ausführst. Mit `RUN_TEST=False` wird zunächst nur auf Trainings- und Validierungsdaten gearbeitet; Testauswertung sollte für die festgelegten Vergleichsläufe erfolgen.
4. Jeder Aufruf erzeugt einen neuen Run unter `results/<experiment>/run_NNN/`. Die zusammengeführte Konfiguration und Split-Zuordnungen werden für diesen Lauf gespeichert.
5. Für die Ergebnisanalyse nutze `bias_analysis.ipynb`, `performance_fairness_curve.ipynb` und bei mehreren Seeds `aggregate_seed_runs.ipynb`.

Die zentrale Funktion ist `src.experiments.run.run_experiment(config, experiment_name)`. Experimente sollten über `build_experiment_plan` im Notebook vorbereitet werden; so werden Konfigurationsdateien konsistent zusammengesetzt und Runs nachvollziehbar benannt. Die Reihenfolge aktiver textbasierter Mitigationen ist Resampling, CDA und anschließend CLP.

## Konfiguration und Ergebnisse

Die Konfiguration ist modular aufgebaut:

- `configs/bert_lora.yaml` oder `configs/bert_full_finetune.yaml`
- `configs/training.yaml`
- `configs/evaluation.yaml`
- eine Datei unter `configs/datasets/`
- eine oder mehrere Dateien unter `configs/mitigation/`

Ein Run speichert mindestens einen unveränderlichen `config.yaml`-Snapshot, Status- und Zusammenfassungsdateien, Trainings- und Validierungsmetriken sowie Mitigation- und Datenberichte. Je nach Evaluationseinstellung kommen Vorhersagen, gruppenbezogene Kennzahlen, Counterfactual-Auswertungen, Checkpoint-Auswertungen und Loss-Diagnostiken hinzu. Die wichtigsten Ausgabedateien und Kennzahlen sind in [docs/architecture.md](docs/architecture.md#run-ausgaben-und-wichtige-artefakte) erläutert.

## Daten und Reproduzierbarkeit

- Datensatzspalten und Label-Mapping werden in der jeweiligen Dataset-YAML angegeben.
- Die Standardpipeline bereinigt und labelt Gender-Begriffe, behandelt überlange Beispiele gemäß `tokenization.overlength_policy` und erstellt danach die Splits.
- Splits werden mit Metadaten und Zuordnungen gesichert; identische bereinigte Texte werden demselben Split zugeordnet.
- Trainings-Seeds und Split-Seed sind getrennte Einstellungen. In Seed-Vergleichen werden Einzelruns zunächst separat ausgewertet.
- Der Run-Snapshot enthält Git-Commit und Dirty-Status, sofern Git verfügbar ist.

## Hinweise

- `evaluation.run_test` steuert, ob der Testsplit ausgewertet wird. Für Methodenauswahl und Hyperparameterentscheidungen ist der Validierungssplit vorgesehen.
- Checkpoint-Fairnessauswertungen benötigen erhaltene Checkpoints; die Runner-Konfiguration weist auf inkompatible Einstellungen wie Early Stopping oder eine begrenzte Checkpoint-Aufbewahrung hin.
- `loss_components.csv` und `loss_components.png` zeigen CE-, CLP- und Gesamt-Loss, wenn diese getrennt protokolliert wurden.
- Die Experimente verwenden ein lexikonbasiertes, an ITS angelehntes Gender-Labeling. Die Gender-Gruppen sind Analysegruppen und bilden keine vollständige Erfassung von Geschlechtsidentität ab.
