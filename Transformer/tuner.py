#!/usr/bin/env python3.14
import os
import argparse
import subprocess
import re
import optuna

def run_training_trial(model, epochs, batch_size, lr, weight_decay, dropout_rate, lr_decay_gamma, num_layers=None):
    """
    Spawns train.py as a subprocess with the given hyperparameters
    and parses the output to retrieve the final validation AUC.
    """
    cmd = [
        "python3.14", "train.py",
        "--device", "mps",
        "--model", model,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", f"{lr:.2e}",
        "--weight_decay", f"{weight_decay:.2e}"
    ]
    if dropout_rate is not None:
        cmd += ["--dropout_rate", f"{dropout_rate:.3f}"]
    if lr_decay_gamma is not None:
        cmd += ["--lr_decay_gamma", f"{lr_decay_gamma:.3f}"]
    if num_layers is not None:
        cmd += ["--num_layers", str(num_layers)]
        
    print(f"\n--- Running trial: {' '.join(cmd)} ---")
    
    # Run training as a subprocess to cleanly free resources on completion
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Trial failed with return code {result.returncode}!")
        print("Error details:", result.stderr)
        return 0.0  # Return worst performance if it crashed
        
    # Parse stdout to find the best/final Validation AUC
    # train.py prints: "Validation AUC: 0.7780"
    auc_val = 0.0
    auc_match = re.search(r"Validation AUC:\s*([0-9.]+)", result.stdout)
    if auc_match:
        auc_val = float(auc_match.group(1))
    else:
        print("Could not find validation AUC in training output!")
        return 0.0

    # Parse KS test p-values to guard against overfitting
    ks_bkg_match = re.search(r"ROOT KS test - Background \(TTLJ\) p-value:\s*([0-9.]+)", result.stdout)
    ks_sig_match = re.search(r"ROOT KS test - Signal \(AtoBB\) p-value:\s*([0-9.]+)", result.stdout)
    
    ks_bkg = float(ks_bkg_match.group(1)) if ks_bkg_match else 1.0
    ks_sig = float(ks_sig_match.group(1)) if ks_sig_match else 1.0
    
    score = auc_val * (1-max(abs(ks_bkg-0.5), abs(ks_sig-0.5)))
    print(f"Trial completed successfully. Validation AUC: {auc_val:.4f} (Background KS: {ks_bkg:.4f}, Signal KS: {ks_sig:.4f}, Score: {score:.4f})")
    return score, auc_val

def main():
    parser = argparse.ArgumentParser(description="Hyperparameter Tuner for ATobb Classifier")
    parser.add_argument("--method", type=str, choices=["bayesian", "grid"], default="bayesian",
                        help="Tuning algorithm: bayesian (TPE) or grid search")
    parser.add_argument("--model", type=str, default="SingleTiered_perm",
                        choices=["SingleTiered_perm", "SingleTiered_obj", "TwoTiered", "FullyConnected", "FullyConnected_Transformer"])
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per trial")
    parser.add_argument("--n_trials", type=int, default=15, help="Number of trials (only for bayesian)")
    args = parser.parse_args()

    # Define hyperparameter search space
    # (Optuna will sample from this grid or search continuously depending on the sampler)
    search_space = {
        "epochs": [50, 100, 150, 200],
        "batch_size": [128, 256, 512],
        "lr": [1e-5, 5e-5, 1e-4, 3e-4],
        "weight_decay": [1e-7, 1e-6, 1e-5],
        "dropout_rate": [0.0, 0.1, 0.2, 0.3],
        "lr_decay_gamma": [0.9, 0.95, 0.98, 1.0]
    }
    model_uses_num_layers = args.model in ["TwoTiered", "SingleTiered_perm", "SingleTiered_obj", "FullyConnected_Transformer"]
    if model_uses_num_layers:
        search_space["num_layers"] = [7, 8]

    # Define Optuna objective function
    def objective(trial):
        if args.method == "grid":
            # Grid Search uses discrete categories
            epochs = trial.suggest_categorical("epochs", search_space["epochs"])
            batch_size = trial.suggest_categorical("batch_size", search_space["batch_size"])
            lr = trial.suggest_categorical("lr", search_space["lr"])
            weight_decay = trial.suggest_categorical("weight_decay", search_space["weight_decay"])
            dropout_rate = trial.suggest_categorical("dropout_rate", search_space["dropout_rate"])
            lr_decay_gamma = trial.suggest_categorical("lr_decay_gamma", search_space["lr_decay_gamma"])
            if model_uses_num_layers:
                num_layers = trial.suggest_categorical("num_layers", search_space["num_layers"])
            else:
                num_layers = None
        else:
            # Bayesian Optimization searches continuous logs / floats or categories
            epochs = trial.suggest_categorical("epochs", [50, 100])
            batch_size = trial.suggest_categorical("batch_size", search_space["batch_size"])
            lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-3, log=True)
            dropout_rate = trial.suggest_float("dropout_rate", 0.49, 0.5)
            lr_decay_gamma = trial.suggest_float("lr_decay_gamma", 0.95, 1.0)
            if model_uses_num_layers:
                num_layers = trial.suggest_categorical("num_layers", [7, 8])
            else:
                num_layers = None

        score, validation_auc = run_training_trial(
            model=args.model,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate,
            lr_decay_gamma=lr_decay_gamma,
            num_layers=num_layers
        )
        trial.set_user_attr("validation_auc", validation_auc)
        return score

    # Initialize Study
    if args.method == "grid":
        # Grid sampler exhaustively tries every parameter combination in the search space
        sampler = optuna.samplers.GridSampler(search_space)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        # Compute how many grid combinations there are
        n_combinations = 1
        for val in search_space.values():
            n_combinations *= len(val)
        print(f"Starting Grid Search (Total combinations: {n_combinations})")
        study.optimize(objective, n_trials=n_combinations)
    else:
        # Bayesian TPE sampler efficiently finds paths in continuous parameter landscapes
        sampler = optuna.samplers.TPESampler()
        study = optuna.create_study(direction="maximize", sampler=sampler)
        print(f"Starting Bayesian Optimization (Trials: {args.n_trials})")
        study.optimize(objective, n_trials=args.n_trials)

    # Print results
    print("\n================ Tuning Complete ================")
    best_trial = study.best_trial
    best_val_auc = best_trial.user_attrs.get("validation_auc", 0.0)
    print(f"Best Trial Number: {best_trial.number}")
    print(f"Best Trial Score (Penalized): {best_trial.value:.4f}")
    print(f"Best Trial Validation AUC: {best_val_auc:.4f}")
    print("\nBest Hyperparameters:")
    for k, v in best_trial.params.items():
        if isinstance(v, float) and k in ["lr", "weight_decay"]:
            print(f"  {k}: {v:.2e}")
        elif isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # Summary table
    if model_uses_num_layers:
        header = f"{'Trial':<6} | {'Epochs':<6} | {'Batch':<6} | {'LR':<9} | {'WD':<9} | {'Dropout':<7} | {'Gamma':<6} | {'Layers':<6} | {'Val AUC':<8} | {'Score':<8}"
        sep = "=" * len(header)
        print("\n" + sep)
        print("                                 TRIAL SUMMARY TABLE")
        print(sep)
        print(header)
        print(sep)
        for t in study.trials:
            if t.state != optuna.trial.TrialState.COMPLETE:
                continue
            p = t.params
            val_auc = t.user_attrs.get("validation_auc", 0.0)
            score = t.value if t.value is not None else 0.0
            print(f"{t.number:<6} | {str(p.get('epochs')):<6} | {str(p.get('batch_size')):<6} | {p.get('lr'):.2e} | {p.get('weight_decay'):.2e} | {p.get('dropout_rate'):.3f} | {p.get('lr_decay_gamma'):.3f} | {str(p.get('num_layers')):<6} | {val_auc:.4f} | {score:.4f}")
        print(sep)
    else:
        header = f"{'Trial':<6} | {'Epochs':<6} | {'Batch':<6} | {'LR':<9} | {'WD':<9} | {'Dropout':<7} | {'Gamma':<6} | {'Val AUC':<8} | {'Score':<8}"
        sep = "=" * len(header)
        print("\n" + sep)
        print("                            TRIAL SUMMARY TABLE")
        print(sep)
        print(header)
        print(sep)
        for t in study.trials:
            if t.state != optuna.trial.TrialState.COMPLETE:
                continue
            p = t.params
            val_auc = t.user_attrs.get("validation_auc", 0.0)
            score = t.value if t.value is not None else 0.0
            print(f"{t.number:<6} | {str(p.get('epochs')):<6} | {str(p.get('batch_size')):<6} | {p.get('lr'):.2e} | {p.get('weight_decay'):.2e} | {p.get('dropout_rate'):.3f} | {p.get('lr_decay_gamma'):.3f} | {val_auc:.4f} | {score:.4f}")
        print(sep)

    # Save summary table in CSV format
    import csv
    csv_path = f"models/{args.model}_tuning_summary.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    try:
        with open(csv_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            header = ["trial", "epochs", "batch_size", "lr", "weight_decay", "dropout_rate", "lr_decay_gamma", "num_layers", "val_auc", "score"]
            writer.writerow(header)
            for t in study.trials:
                if t.state != optuna.trial.TrialState.COMPLETE:
                    continue
                p = t.params
                val_auc = t.user_attrs.get("validation_auc", 0.0)
                score = t.value if t.value is not None else 0.0
                row = [
                    t.number,
                    p.get("epochs"),
                    p.get("batch_size"),
                    f"{p.get('lr'):.6e}" if p.get('lr') is not None else "",
                    f"{p.get('weight_decay'):.6e}" if p.get('weight_decay') is not None else "",
                    f"{p.get('dropout_rate'):.6f}" if p.get('dropout_rate') is not None else "",
                    f"{p.get('lr_decay_gamma'):.6f}" if p.get('lr_decay_gamma') is not None else "",
                    p.get("num_layers") if p.get("num_layers") is not None else "",
                    f"{val_auc:.6f}",
                    f"{score:.6f}"
                ]
                writer.writerow(row)
        print(f"\nTuning summary saved to: {csv_path}")
    except Exception as e:
        print(f"\nFailed to save CSV file: {e}")

if __name__ == "__main__":
    main()
