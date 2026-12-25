import optuna
import keras
from .model import build_model, train_model, validate_model


def bayes_search(
    train_data,
    validation_data,
    image_shape,
    n_trials=40,
    max_epochs=100,
    batch_size=16,
    seed=42,
):
    """
    Optuna TPE (Bayesian-style) search for CNN hyperparameters.
    Uses validation MAE as objective. Do not pass the final test set here.
    """
    x_img, x_crack, y = train_data
    vx_img, vx_crack, vy = validation_data

    def objective(trial):
        keras.backend.clear_session()  # 避免多次 trial 累積記憶體
        keras.utils.set_random_seed(seed)
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True)
        dense_units = trial.suggest_categorical("dense_units", [64, 128, 256])
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.25)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)  # <--- 加入 Optuna 搜尋
        batch = trial.suggest_categorical("batch_size", [8, 16, 32])

        model = build_model(
            image_shape=image_shape,
            crack_features=x_crack.shape[1],
            learning_rate=learning_rate,
            dense_units=dense_units,
            dropout_rate=dropout_rate,
            weight_decay=weight_decay,  # <--- 傳入 AdamW
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        )
        train_model(
            model,
            train_data,
            validation_data=validation_data,
            epochs=max_epochs,
            batch_size=batch,
            callbacks=[early_stop],
            verbose=1,  
        )
        metrics = validate_model(model, validation_data, batch_size=batch)
        trial.set_user_attr("val_mae", float(metrics["mae"]))
        return float(metrics["mae"])

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return study