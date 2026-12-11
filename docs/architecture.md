# Architektur und Experimentpipeline

## Komponentenübersicht

Die Codebasis trennt Dateneinlesung und Aufbereitung, Experimentsteuerung, Mitigation, Training und Evaluation. Notebooks wählen Konfigurationen aus und analysieren gespeicherte Runs; die eigentliche Trainingslogik liegt in `src/`.

```mermaid
flowchart TD
    A["YAML-Konfigurationen"] --> B["Experimentplan und Run-Snapshot"]
    C["Lokaler oder Kaggle-Datensatz"] --> D["Aufbereitung und Gender-Labeling"]
    B --> D
    D --> E["Längenbehandlung und gespeicherte Splits"]
    E --> F["Resampling → CDA → CLP-Paarbildung"]
    F --> G["Tokenisierung und Modelltraining"]
    G --> H["Validierung und Checkpoint-Auswertung"]
    G --> I["Optionale Testauswertung"]
    H --> J["Run-Artefakte in results/"]
    I --> J
    J --> K["Analyse-Notebooks"]
```

## Hauptpipeline eines abstrakten Experiments

Ein Aufruf von `run_experiment(config, experiment_name)` führt einen unabhängigen Lauf aus. Der Ablauf ist:

1. **Konfiguration auflösen.** Modell, Training, Evaluation, Dataset und Mitigationen werden zu einer Konfiguration zusammengeführt. Konflikte zwischen YAML-Dateien werden nicht still überschrieben. Standardwerte und Validierungen werden angewandt.
2. **Run anlegen.** Der Runner erstellt `results/<experiment>/run_NNN/` und schreibt die aufgelöste Konfiguration samt Zeitstempel und verfügbaren Git-Metadaten. Bei Fehlern wird `status.json` mit Status und Fehlertyp aktualisiert.
3. **Daten laden und vorbereiten.** Lokale CSV-/Sonderformate oder eine Kaggle-Quelle werden geladen. Die Spalten werden vereinheitlicht (`id`, `text`, `label`), Tweets bereinigt und leere Texte entfernt. `gender_label` wird lexikonbasiert ergänzt.
4. **Längenbehandlung und Splits.** Bei `filter_pairs` werden überlange Beispiele vor dem Split entfernt; alternativ kann die Tokenisierung abschneiden (`truncate`). Danach werden Train-, Validation- und Test-Splits erzeugt bzw. anhand vorhandener Split-Metadaten wiederverwendet. Split-Zuordnungen, Checksummen und Datensatzsignaturen ermöglichen spätere Prüfung und Wiederverwendung.
5. **Trainingsdaten mitigieren.** Nur der Trainingssplit durchläuft die aktiven Methoden in der festen Reihenfolge **Resampling → CDA → CLP**. Resampling verändert die Stichprobenzusammensetzung, CDA ergänzt Gegenbeispiele und CLP erzeugt Paarinformationen für den Zusatzverlust. Die Testdaten werden nicht mitigiert.
6. **Tokenisieren und trainieren.** Trainings- und Validierungsdaten werden mit derselben Tokenisierungsoption vorbereitet. Das Modell wird frisch initialisiert (BERT-Sequenzklassifikator, optional LoRA). CLP-Läufe verwenden einen eigenen Trainer, der CE- und CLP-Loss kombiniert. Die Validierung wird während des Trainings zur Modellbeobachtung und gegebenenfalls für die Auswahl des besten Checkpoints verwendet.
7. **Diagnostik und Modellspeicherung.** Modell, Tokenizer, Trainerzustand, Loss-Historie, Trainingsmetriken und Validierungsmetriken werden gespeichert. Wenn separate Loss-Komponenten verfügbar sind, erzeugt der Runner zusätzlich `loss_components.csv` und `loss_components.png`.
8. **Optionale Evaluation.** Je nach Konfiguration erfolgen zusätzliche Validierungs-Fairness-, Test-, Counterfactual- und Checkpoint-Auswertungen. Für Counterfactual Testing werden geeignete Gender-Begriffe getauscht, Original- und Swap-Vorhersagen gepaart und separat ausgewertet.
9. **Abschluss.** `summary.json` fasst den Lauf zusammen; `status.json` zeigt `completed` oder bei einem Fehler `failed`.

## Pipeline-Diagramm im Detail

```mermaid
flowchart LR
    A["Dataset laden"] --> B["Spalten und Labels normalisieren"]
    B --> C["Text bereinigen und Gender-Label ergänzen"]
    C --> D["Länge filtern oder abschneiden"]
    D --> E["Train / Validation / Test splitten"]
    E --> F["Nur Train: Mitigationen"]
    F --> G["Tokenisieren"]
    G --> H["Modell trainieren und auf Validation beobachten"]
    H --> I["Modell und Run-Metriken speichern"]
    I --> J["Optional: Test, Swaps und Checkpoints evaluieren"]
    J --> K["CSV, JSON und Plots für Analysen"]
```

## Konfigurationsbausteine

| Datei/Ordner | Zuständigkeit |
| --- | --- |
| `configs/bert_lora.yaml` | Modellbasis und LoRA-Parameter |
| `configs/bert_full_finetune.yaml` | Modellbasis ohne LoRA |
| `configs/training.yaml` | Lernrate, Batchgröße, Epochen, Seed, Checkpoint- und Trainingsverhalten |
| `configs/evaluation.yaml` | Test-, Counterfactual- und Checkpoint-Evaluation |
| `configs/datasets/*.yaml` | Datenquelle, Spalten, Label-Mapping und Split-Parameter |
| `configs/mitigation/*.yaml` | Baseline, Resampling, CDA, CLP und Ausschluss von Held-out-Terms |

`ExperimentConfig.from_files` führt die Komponenten rekursiv zusammen. Identische Werte sind zulässig; widersprüchliche Einträge lösen einen Fehler aus, damit Änderungen nicht unbemerkt eine andere Einstellung überschreiben. Der Run-Snapshot unter `config.yaml` ist die maßgebliche Konfiguration des konkreten Laufs.

## Mitigation und Fairness-Evaluation

- **Resampling** und **CDA** arbeiten mit den Trainingszeilen und erzeugen Berichte über die ausgeführte Veränderung. Herkunfts- und Wurzel-IDs unterstützen das Nachvollziehen von Zeilen.
- **CLP** bildet geeignete Original-/Swap-Paare und ergänzt zur Klassifikations-Loss einen gewichteten Paarverlust. Der CLP-Parameter wird als `mitigation.clp.clp_lambda` konfiguriert.
- **Gruppenmetriken** werden für die lexikonbasierten Gruppen berechnet, darunter male, female, equal und none. Der direkte Gruppenvergleich in den gespeicherten Gap-Ausgaben ist Female minus Male.
- **Counterfactual-Metriken** vergleichen Vorhersagen vor und nach Gender-Swaps, etwa Flip Rate, Mean Change und CTF Gap. Bootstrap-Intervalle werden bei den entsprechenden Evaluationen mitgespeichert.
- **Checkpoint-Auswertungen** prüfen gespeicherte Modellstände auf dem Validierungssplit. Der Runner verlangt dafür Einstellungen, die das Aufbewahren der benötigten Checkpoints ermöglichen.

## Run-Ausgaben und wichtige Artefakte

Ein typischer Ergebnisordner enthält je nach Konfiguration:

| Artefakt | Inhalt |
| --- | --- |
| `config.yaml` | Aufgelöste, unveränderliche Run-Konfiguration und Metadaten |
| `split_assignments.csv`, `split_metadata.json` | Beispielzuordnungen, Signaturen und Prüfinformationen für Splits |
| `data_report.json`, `gender_class_distribution.csv` | Split-Größen, Längenbehandlung und Verteilungen |
| `mitigation_report.json`, `training_rows.csv` | Mitigation-Einstellungen und Trainingszeilen-Lineage |
| `model/`, `checkpoints/`, `trainer_state.json` | Trainiertes Modell und Checkpoint-/Trainerzustände |
| `training_metrics.json`, `validation_metrics.json`, `summary.json` | Trainings-, Validierungs- und Run-Zusammenfassung |
| `loss_components.csv`, `loss_components.png` | CE-, CLP-, gewichteter CLP- und Gesamt-Loss, sofern protokolliert |
| `predictions.csv`, `normal/` | Vorhersagen und Gruppen-/Klassifikationsmetriken für den Testsplit |
| `swapped_predictions.csv`, `paired_predictions.csv`, `counterfactual/` | Counterfactual-Vorhersagen, Paarvergleich und Kennzahlen |
| `checkpoint_summary.csv` | Zusammenfassung der ausgewerteten Checkpoints |

Die genaue Menge hängt von `evaluation.run_test`, `counterfactual_testing`, `validation_fairness` und `checkpoint_fairness` ab. `results/` ist generierter Output und wird durch `.gitignore` vom Git-Tracking ausgeschlossen.

## Zentrale Quellmodule

| Modul | Aufgabe |
| --- | --- |
| `src/data/dataset.py` | Datensätze laden und Text-/Label-Spalten vorbereiten |
| `src/data/text_processing.py`, `gender_labeling.py` | Textbereinigung, Gender-Gruppen und Gender-Swaps |
| `src/data/splits.py`, `tokenization.py` | Wiederverwendbare Splits und gemeinsame Tokenisierung |
| `src/experiments/config_manager.py`, `plan.py`, `run.py` | YAML-Zusammenführung, Grid-Planung und Run-Lebenszyklus |
| `src/mitigation/apply.py`, `resample.py`, `cda.py`, `clp.py` | Mitigation-Logik und CLP-Trainingserweiterung |
| `src/training/model.py`, `train.py`, `loss_diagnostics.py` | Modell-/Traineraufbau und Trainingsdiagnostik |
| `src/evaluation/` | Vorhersagen, Fairness- und Counterfactual-Metriken, Bootstrap und Export |
