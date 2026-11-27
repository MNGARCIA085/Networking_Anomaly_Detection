import pandas as pd

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from network_anomaly_detection.data.data_module import DataModule
from network_anomaly_detection.preprocessing.registry import PREP_REGISTRY
from network_anomaly_detection.infra.logging.mlflow_logger import MLFlowLogger
from network_anomaly_detection.experiment.experiment import Experiment
from network_anomaly_detection.evaluation.evaluator import Evaluator


from network_anomaly_detection.utils.seeding import seed_everything


@hydra.main(
    config_path="../config",
    config_name="config",
    version_base=None,
)
def main(cfg: DictConfig):

    # Seed
    seed = int(cfg["random_state"])
    seed_everything(seed)

    # --------------------------------------------------
    # Data
    # --------------------------------------------------


    # config to dict
    cfg = OmegaConf.to_container(cfg, resolve=True)


    data_module = DataModule(
                train_path = "data/processed/v1/train.csv",
                val_path = "data/processed/v1/val.csv",
            )


    X_train, y_train, X_val, y_val = data_module.load_train_val()



    for name, y in [("Train", y_train), ("Validation", y_val)]:
        proportions = y.value_counts(normalize=True).sort_index()
        counts = y.value_counts().sort_index()

        print(f"\n{name} — {len(y):,} samples")
        print(pd.DataFrame({
            "count": counts,
            "proportion": proportions,
        }).fillna(0).to_string())


    #print("Train labels:", y_train.value_counts().to_dict())
    #print("Validation labels:", y_val.value_counts().to_dict())



    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------



    prep_cls = PREP_REGISTRY[
        cfg['prep']['name']
    ]

    prep = prep_cls(
        cfg['prep']
    )


    # Prep handles model-specific sample selection
    # For ex, AEs are trained only with normal data
    X_train, y_train = prep.select_training_data(X_train, y_train)

    # Fit preprocessing ONLY on training data.
    prep.fit(
        X_train,
        y_train,
    )




    # --------------------------------------------------
    # Experiment
    # --------------------------------------------------
 
    logger = MLFlowLogger(
        tracking_db=to_absolute_path(cfg['paths']['mlflow_db']),
        artifact_dir=to_absolute_path(cfg['paths']['mlflow_artifacts']),
    )



    cfg.pop("tuning")
    
    experiment = Experiment(
        cfg=cfg,
        logger=logger,
    )


    evaluator = Evaluator()

    result = experiment.run(
        prep=prep, # already fit
        evaluator=evaluator,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        run_name=f"{cfg['models']['name']}_baseline",
        metadata={
            "seed":cfg["random_state"],
        },
    )


    print(cfg)

    return result


if __name__ == "__main__":
    main()




"""
python -m scripts.2_train prep=isoforest

python -m scripts.2_train prep=ae training=ae_isoforest models=ae_isoforest



python -m scripts.2_train prep=ae training=ae_isoforest models=ae_isoforest tuning=ae_isoforest

ae_iso puede usar el prep de ae

python -m scripts.2_train prep=isoforest training=isoforest models=isoforest


+tuning



later -> validate valid combinations
add a preset


"""




# hydra multirun: python -m scripts.train -m model_type=ae,vae


"""
# Sequential
python scripts/train.py -m model=ae,transformer_ae

# Parallel
python scripts/train.py -m model=ae,transformer_ae hydra.launcher.n_jobs=2
"""