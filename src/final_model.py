"""Entrenamiento y evaluación final de una arquitectura sobre el split fijo.

Entrena el modelo sobre ``train`` con early stopping y selección clínica del
checkpoint sobre ``val`` (mismo criterio que usan los folds de la CV), y
después evalúa por única vez sobre ``test`` con el umbral fijado en validación.

Protocolo de "modelo final": la época y el umbral se eligen sobre val, nunca sobre test, así que las cifras
de test no arrastran el sesgo de selección de la CV.

El entrenamiento es reanudable: tras cada época se guarda ``<out>.resume.pt``; si la corrida se corta,
volvé a ejecutar el MISMO comando y continúa desde la última época completada (no arranca de cero).

python -m src.final_model --arch 2d --loss focal --focal-alpha 0.25  --out results/cv_run_2d/cv_final_focal_a025_2d_trainval.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import (
    BATCH_SIZE,
    DATASET_DIR,
    EPOCHS,
    FOCAL_ALPHA,
    FOCAL_GAMMA,
    LEARNING_RATE,
    NEG_POS_RATIO,
    NOISE_STD,
    NUM_WORKERS,
    PATIENCE,
    SEED,
    SPLIT_FILE,
    WEIGHT_DECAY,
)
from src.evaluate import evaluate_checkpoint_on_split, print_evaluation_report
from src.preprocessing import compute_stats_for_patients
from src.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento + evaluación final (split fijo train/val/test).")
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--split-file", type=str, default=str(SPLIT_FILE))
    parser.add_argument("--arch", type=str, default="1d", choices=["1d", "2d"])
    parser.add_argument("--loss", type=str, default="focal", choices=["bce", "focal"])
    parser.add_argument("--focal-alpha", type=float, default=FOCAL_ALPHA)
    parser.add_argument("--focal-gamma", type=float, default=FOCAL_GAMMA)
    parser.add_argument("--out", type=str, required=True, help="Ruta del checkpoint a guardar.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--neg-pos-ratio", type=float, default=NEG_POS_RATIO)
    parser.add_argument("--noise-std", type=float, default=NOISE_STD)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=None, help="'cuda' o 'cpu'.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience <= 0:
        sys.exit("epochs, batch-size y patience deben ser mayores que cero")

    data_dir = Path(args.data_dir)
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    out = Path(args.out)

    # Escalador robusto calculado SOLO con los pacientes de train (sin fuga).
    scaler_stats = compute_stats_for_patients(
        data_dir, split["train"], split=split, verbose=False, representation=args.arch
    )

    train_summary = train_model(
        data_dir=data_dir,
        split=split,
        scaler_stats=scaler_stats,
        out=out,
        device=args.device,
        loss=args.loss,
        focal_alpha=args.focal_alpha if args.loss == "focal" else None,
        focal_gamma=args.focal_gamma if args.loss == "focal" else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        neg_pos_ratio=args.neg_pos_ratio,
        noise_std=args.noise_std,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=True,
        arch=args.arch,
    )

    # Entrenamiento completo: se descarta el estado de reanudación para que una
    # futura corrida con el mismo --out arranque limpia.
    out.with_name(out.stem + ".resume.pt").unlink(missing_ok=True)

    # Evaluación única sobre test (umbral y época ya fijados en val, guardados en el checkpoint).
    test_res = evaluate_checkpoint_on_split(
        out,
        data_dir=data_dir,
        split=split,
        split_name="test",
        device=args.device,
    )
    print_evaluation_report(test_res)

    report = {
        "checkpoint": str(out),
        "arch": args.arch,
        "loss": args.loss,
        "focal_alpha": args.focal_alpha if args.loss == "focal" else None,
        "focal_gamma": args.focal_gamma if args.loss == "focal" else None,
        "epochs_requested": args.epochs,
        "best_epoch": train_summary["best_epoch"],
        "best_selection_metric": train_summary["best_selection_metric"],
        "threshold": train_summary["op_threshold"],
        "train": {
            "best_val_loss": train_summary["best_val_loss"],
            "op_threshold": train_summary["op_threshold"],
            "op_metrics": train_summary["op_metrics"],
        },
        "test": test_res,
    }
    report_path = out.with_name(out.stem + ".final_result.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nReporte final: {report_path}")


if __name__ == "__main__":
    main()
